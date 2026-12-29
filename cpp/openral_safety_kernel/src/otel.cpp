// SPDX-License-Identifier: Apache-2.0
// OTel tracing for the C++ safety kernel.

#include "openral_safety_kernel/otel.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include <arpa/inet.h>
#include <opentelemetry/context/propagation/global_propagator.h>
#include <opentelemetry/context/propagation/text_map_propagator.h>
#include <opentelemetry/exporters/otlp/otlp_http_exporter_factory.h>
#include <opentelemetry/exporters/otlp/otlp_http_exporter_options.h>
#include <opentelemetry/sdk/resource/resource.h>
#include <opentelemetry/sdk/trace/batch_span_processor_factory.h>
#include <opentelemetry/sdk/trace/batch_span_processor_options.h>
#include <opentelemetry/sdk/trace/tracer_provider_factory.h>
#include <opentelemetry/trace/noop.h>
#include <opentelemetry/trace/propagation/http_trace_context.h>
#include <opentelemetry/trace/provider.h>

#include <rclcpp/logging.hpp>

namespace osk_otel = openral_safety_kernel::otel;
namespace otel_api = opentelemetry;
namespace otel_sdk_trace = opentelemetry::sdk::trace;
namespace otel_sdk_resource = opentelemetry::sdk::resource;
namespace otel_otlp = opentelemetry::exporter::otlp;

namespace {

constexpr const char* kEnvOtlpEndpoint = "OTEL_EXPORTER_OTLP_ENDPOINT";
constexpr const char* kEnvOtlpTracesEndpoint = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT";
constexpr const char* kTracerName = "openral_safety_kernel";

std::mutex g_init_mutex;
bool g_initialized = false;

// W3C trace-context carrier backed by a flat map; the
// HttpTraceContext propagator reads ``traceparent`` / ``tracestate``
// keys from this kind of carrier (identical to the Python side which
// goes through opentelemetry's stock TraceContextTextMapPropagator).
class MapCarrier : public otel_api::context::propagation::TextMapCarrier {
public:
  otel_api::nostd::string_view Get(otel_api::nostd::string_view key) const noexcept override {
    const auto it = headers_.find(std::string(key.data(), key.size()));
    if (it == headers_.end()) {
      return {};
    }
    return it->second;
  }

  void Set(otel_api::nostd::string_view key, otel_api::nostd::string_view value) noexcept override {
    headers_[std::string(key.data(), key.size())] = std::string(value.data(), value.size());
  }

  std::map<std::string, std::string> headers_;
};

// The value of a variable; empty when it is not set.
std::string env_or_empty(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? value : "";
}

// Whether libcurl may send an ``http://`` request to a proxy. It ignores HTTP_PROXY, and a no_proxy
// that names the collector is not looked at here.
bool has_proxy() {
  return !(env_or_empty("http_proxy") + env_or_empty("all_proxy") + env_or_empty("ALL_PROXY"))
              .empty();
}

// ``url`` with its scheme in lower case, the only one for which the SDK checks the collector's
// certificate, and without ``user:password@``, which the SDK does not send as a login.
std::string normalized(std::string url) {
  const std::size_t separator = url.find("://");
  const std::size_t host = separator == std::string::npos ? 0 : separator + 3;
  std::transform(url.begin(), url.begin() + static_cast<std::ptrdiff_t>(host), url.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const std::size_t at = url.substr(0, url.find_first_of("/?#", host)).rfind('@');
  if (at != std::string::npos && at >= host) {
    url.erase(host, at + 1 - host);
  }
  return url;
}

// The loopback, private, link-local and unspecified addresses: ``_OWN_NETWORKS`` in otlp.py.
bool own_ipv4(const unsigned char* a) noexcept {
  return a[0] == 127 || a[0] == 10 || (a[0] == 172 && (a[1] & 0xF0) == 16) ||
         (a[0] == 192 && a[1] == 168) || (a[0] == 169 && a[1] == 254) ||
         (a[0] == 0 && a[1] == 0 && a[2] == 0 && a[3] == 0);
}

bool own_ipv6(const in6_addr& address) noexcept {
  if (IN6_IS_ADDR_V4MAPPED(&address)) {
    return own_ipv4(&address.s6_addr[12]);
  }
  return IN6_IS_ADDR_LOOPBACK(&address) || IN6_IS_ADDR_UNSPECIFIED(&address) ||
         IN6_IS_ADDR_LINKLOCAL(&address) || (address.s6_addr[0] & 0xFE) == 0xFC;
}

bool all_of(std::string_view text, int (*is_class)(int)) noexcept {
  return std::all_of(text.begin(), text.end(),
                     [is_class](unsigned char c) { return is_class(c) != 0; });
}

// Whether opentelemetry-cpp 1.16.1 can parse ``url``. On the exporter's thread it takes the text
// between the first ``:`` after the scheme and the next ``/`` or ``?`` for the port. An exception
// there, for an IPv6 address or a port that is no number, would end the process: so only
// ``host[:port]`` with a port from 1 to 65535, and no other ``:`` where the port is left out.
// Nor an ``@`` that ``normalized`` left: it may end a password with a ``/``, ``?`` or ``#``, and
// then the host is another one than it seems. otlp.py refuses it, too.
bool sdk_can_parse(std::string_view url) noexcept {
  if (url.find('@') != std::string_view::npos) {
    return false;
  }
  const std::size_t separator = url.find("://");
  if (separator != std::string_view::npos) {
    const std::string_view scheme = url.substr(0, separator);
    if (scheme != "http" && scheme != "https") {
      return false;
    }
    url.remove_prefix(separator + 3);
  }
  const std::size_t host_end = url.find_first_of(":/?");
  const std::string_view host = url.substr(0, host_end);
  if (host.empty() || !std::all_of(host.begin(), host.end(), [](unsigned char c) {
        return isalnum(c) != 0 || c == '-' || c == '_' || c == '.';
      })) {
    return false;
  }
  if (host_end == std::string_view::npos || url[host_end] != ':') {
    return url.find(':') == std::string_view::npos;
  }
  url.remove_prefix(host_end + 1);
  const std::string_view port = url.substr(0, url.find_first_of("/?"));
  constexpr std::size_t kMaxPortDigits = 5;
  if (port.empty() || port.size() > kMaxPortDigits || !all_of(port, isdigit)) {
    return false;
  }
  int number = 0;
  for (const char digit : port) {
    number = number * 10 + (digit - '0');
  }
  return number >= 1 && number <= 65535;
}

}  // namespace

namespace openral_safety_kernel::otel {

bool may_carry_headers(std::string_view url) noexcept {
  constexpr std::string_view kHttps = "https://";
  constexpr std::string_view kHttp = "http://";
  constexpr std::string_view kLocalhost = ".localhost";
  if (url.substr(0, kHttps.size()) == kHttps) {
    return true;
  }
  if (url.substr(0, kHttp.size()) == kHttp) {
    url.remove_prefix(kHttp.size());
  } else if (url.find("://") != std::string_view::npos) {
    return false;
  }
  url = url.substr(0, url.find('/'));

  // host[:port]; an IPv6 address is in brackets.
  const bool ipv6 = !url.empty() && url.front() == '[';
  const std::size_t end = ipv6 ? url.find(']') : url.find(':');
  std::string_view host = url.substr(0, end);
  std::string_view port = end == std::string_view::npos ? "" : url.substr(end + (ipv6 ? 1 : 0));
  if (!port.empty() &&
      (port.size() == 1 || port.front() != ':' || !all_of(port.substr(1), isdigit))) {
    return false;
  }
  if (ipv6) {
    host.remove_prefix(1);
    host = host.substr(0, host.find('%'));  // the interface of a link-local address
  }

  char name[INET6_ADDRSTRLEN] = {};  // inet_pton needs the terminator; it looks no name up
  if (host.size() < sizeof(name)) {
    std::copy(host.begin(), host.end(), name);
    in_addr v4{};
    in6_addr v6{};
    if (ipv6) {
      return end != std::string_view::npos && inet_pton(AF_INET6, name, &v6) == 1 && own_ipv6(v6);
    }
    if (inet_pton(AF_INET, name, &v4) == 1) {
      return own_ipv4(reinterpret_cast<const unsigned char*>(&v4));
    }
  }

  // A name without a dot, or under .localhost. A number is an address too: 0x8080808 is 8.8.8.8.
  const bool localhost = host.size() > kLocalhost.size() &&
                         std::equal(kLocalhost.rbegin(), kLocalhost.rend(), host.rbegin(),
                                    [](char want, unsigned char c) { return want == tolower(c); });
  const bool is_name =
      !host.empty() && std::all_of(host.begin(), host.end(), [localhost](unsigned char c) {
        return isalnum(c) != 0 || c == '-' || c == '_' || (localhost && c == '.');
      });
  const bool hex = host.size() > 1 && host[0] == '0' && (host[1] == 'x' || host[1] == 'X') &&
                   all_of(host.substr(2), isxdigit);
  return is_name && !all_of(host, isdigit) && !hex;
}

bool initialize_tracing(const std::string& service_name) {
  std::lock_guard<std::mutex> lock(g_init_mutex);
  if (g_initialized) {
    return false;
  }

  const std::string configured = env_or_empty(kEnvOtlpEndpoint);
  std::string base = configured.empty() ? kDefaultOtlpHttpEndpoint : configured;
  // OTel HTTP exporter wants the full /v1/traces URL — match what
  // openral_observability._sdk.py:160-164 builds.
  while (!base.empty() && base.back() == '/') {
    base.pop_back();
  }
  const std::string traces_url = base + "/v1/traces";

  otel_otlp::OtlpHttpExporterOptions exporter_opts;
  exporter_opts.url = normalized(traces_url);
  if (!sdk_can_parse(exporter_opts.url)) {
    // Without the address: it can hold a token.
    RCLCPP_WARN(
        rclcpp::get_logger(kTracerName),
        "telemetry.endpoint_unusable: the kernel runs without traces, because it cannot "
        "use the address in OTEL_EXPORTER_OTLP_ENDPOINT. Write http:// or https://, a host "
        "name or IPv4 address, and a port from 1 to 65535; IPv6 addresses do not work. Write "
        "an @ in a password, path or query as %%40.");
    return false;
  }
  // The options hold the headers of the environment, such as a collector's token. They go only to
  // the collector they are meant for, and never in clear text beyond the deployer's own network or
  // to a proxy: libcurl takes one from the environment for any address, also a private one.
  const std::string traces_endpoint = env_or_empty(kEnvOtlpTracesEndpoint);
  const bool meant_for_it =
      !configured.empty() && (traces_endpoint.empty() || traces_endpoint == traces_url);
  if (!exporter_opts.http_headers.empty() &&
      !(meant_for_it && may_carry_headers(exporter_opts.url) &&
        (exporter_opts.url.rfind("https://", 0) == 0 || !has_proxy()))) {
    exporter_opts.http_headers.clear();
    // Without the address: it can hold a token too.
    RCLCPP_WARN(rclcpp::get_logger(kTracerName),
                "telemetry.headers_withheld: traces are sent without the OTLP headers. The kernel "
                "sends them only to the collector of OTEL_EXPORTER_OTLP_ENDPOINT, and without "
                "https:// only if that is certainly on your own network and none of http_proxy, "
                "all_proxy and ALL_PROXY is set.");
  }
  // Default OtlpHttpExporterOptions::content_type is binary protobuf,
  // which is what the dashboard's FastAPI ingress expects.

  auto exporter = otel_otlp::OtlpHttpExporterFactory::Create(exporter_opts);

  // BatchSpanProcessor ferries spans off the hot path on a background
  // thread — the validator stays alloc-free (test_no_alloc.cpp still
  // passes). Defaults are fine for the safety chunk rate (≪1 kHz).
  otel_sdk_trace::BatchSpanProcessorOptions bsp_opts;
  auto processor = otel_sdk_trace::BatchSpanProcessorFactory::Create(std::move(exporter), bsp_opts);

  // Resource attributes: service.name latches the dashboard's
  // _service_name field (store.py:680).
  otel_sdk_resource::ResourceAttributes attrs = {
      {"service.name", service_name},
  };
  auto resource = otel_sdk_resource::Resource::Create(attrs);

  auto provider = otel_sdk_trace::TracerProviderFactory::Create(std::move(processor), resource);
  // ``provider`` is unique_ptr; the API's SetTracerProvider wants a
  // nostd::shared_ptr<TracerProvider>.
  otel_api::nostd::shared_ptr<otel_api::trace::TracerProvider> api_provider(provider.release());
  otel_api::trace::Provider::SetTracerProvider(api_provider);

  // Install the W3C TraceContext propagator so traceparent strings
  // injected by the Python runner round-trip through this process.
  otel_api::context::propagation::GlobalTextMapPropagator::SetGlobalPropagator(
      otel_api::nostd::shared_ptr<otel_api::context::propagation::TextMapPropagator>(
          new otel_api::trace::propagation::HttpTraceContext()));

  g_initialized = true;
  return true;
}

void shutdown_tracing() {
  std::lock_guard<std::mutex> lock(g_init_mutex);
  if (!g_initialized) {
    return;
  }
  auto provider = otel_api::trace::Provider::GetTracerProvider();
  // Down-cast to the SDK provider so we can call ForceFlush + Shutdown.
  auto* sdk_provider = dynamic_cast<otel_sdk_trace::TracerProvider*>(provider.get());
  if (sdk_provider != nullptr) {
    sdk_provider->ForceFlush(std::chrono::microseconds(2'000'000));
    // opentelemetry-cpp 1.16.1 has no-arg Shutdown(); the deadline is
    // already absorbed by the preceding ForceFlush call.
    sdk_provider->Shutdown();
  }
  // Replace with a no-op provider so subsequent tracer() calls don't
  // touch the now-shut-down BatchSpanProcessor.
  otel_api::nostd::shared_ptr<otel_api::trace::TracerProvider> noop(
      new otel_api::trace::NoopTracerProvider());
  otel_api::trace::Provider::SetTracerProvider(noop);
  g_initialized = false;
}

otel_api::nostd::shared_ptr<otel_api::trace::Tracer> tracer() {
  auto provider = otel_api::trace::Provider::GetTracerProvider();
  return provider->GetTracer(kTracerName);
}

otel_api::context::Context extract_parent_context(const std::string& traceparent) {
  if (traceparent.empty()) {
    return otel_api::context::Context{};
  }
  MapCarrier carrier;
  carrier.headers_["traceparent"] = traceparent;
  auto propagator = otel_api::context::propagation::GlobalTextMapPropagator::GetGlobalPropagator();
  // 1.16.1's TextMapPropagator::Extract takes a non-const lvalue ref for
  // the parent context; bind to a named empty Context.
  otel_api::context::Context empty_ctx;
  return propagator->Extract(carrier, empty_ctx);
}

}  // namespace openral_safety_kernel::otel
