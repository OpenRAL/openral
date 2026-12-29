// SPDX-License-Identifier: Apache-2.0
// Which collector gets the OTLP headers of the environment: the kernel's real exporter against an
// HTTP listener on loopback. ``0x7f000001`` reaches it too, but nothing in the name proves it.

#include "openral_safety_kernel/otel.hpp"

#include <cstdlib>
#include <string>
#include <thread>

#include <poll.h>
#include <unistd.h>

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>

namespace otel = openral_safety_kernel::otel;

namespace {

constexpr int kDefaultPort = 4318;

// Answers one request and keeps its text.
class Collector {
public:
  explicit Collector(int port = 0) : fd_(socket(AF_INET, SOCK_STREAM, 0)) {
    const int on = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<uint16_t>(port));
    socklen_t size = sizeof(address);
    auto* generic = reinterpret_cast<sockaddr*>(&address);
    listening = bind(fd_, generic, size) == 0 && listen(fd_, 1) == 0 &&
                getsockname(fd_, generic, &size) == 0;
    port_ = ntohs(address.sin_port);
    if (listening) {
      thread_ = std::thread([this] { serve(); });
    }
  }
  ~Collector() {
    if (thread_.joinable()) {
      thread_.join();
    }
    close(fd_);
  }
  Collector(const Collector&) = delete;
  Collector& operator=(const Collector&) = delete;

  std::string request() {
    thread_.join();
    return request_;
  }
  std::string port() const { return std::to_string(port_); }

  bool listening = false;

private:
  void serve() {
    pollfd ready{fd_, POLLIN, 0};
    if (poll(&ready, 1, 10'000) != 1) {
      return;
    }
    const int client = accept(fd_, nullptr, nullptr);
    char buffer[4096];
    while (request_.find("\r\n\r\n") == std::string::npos) {
      const ssize_t got = recv(client, buffer, sizeof(buffer), 0);
      if (got <= 0) {
        break;
      }
      request_.append(buffer, static_cast<std::size_t>(got));
    }
    const std::string answer = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    send(client, answer.data(), answer.size(), MSG_NOSIGNAL);
    shutdown(client, SHUT_WR);
    while (recv(client, buffer, sizeof(buffer), 0) > 0) {
    }
    close(client);
  }

  int fd_;
  int port_ = 0;
  std::string request_;
  std::thread thread_;
};

class OtelHeadersTest : public ::testing::Test {
protected:
  void SetUp() override {
    for (const char* name :
         {"OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
          "OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS", "http_proxy",
          "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"}) {
      unsetenv(name);
    }
    set("OTEL_EXPORTER_OTLP_HEADERS", "x-tenant=s3cret-a");
    set("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "authorization=s3cret-b");
  }
  void TearDown() override { otel::shutdown_tracing(); }

  static void set(const char* name, const std::string& value) { setenv(name, value.c_str(), 1); }

  // Sends one span; returns the request, and what was logged in ``log``.
  std::string send_a_span(Collector& collector) {
    testing::internal::CaptureStderr();
    EXPECT_TRUE(otel::initialize_tracing());
    otel::tracer()->StartSpan(otel::kSafetyCheckSpanName)->End();
    otel::shutdown_tracing();
    log = testing::internal::GetCapturedStderr();
    return collector.request();
  }

  void expect_sent(const std::string& request, bool with_headers,
                   const std::string& start = "POST /v1/traces") {
    EXPECT_EQ(request.rfind(start, 0), 0u) << request;
    EXPECT_EQ(request.find("s3cret-a") != std::string::npos, with_headers) << request;
    EXPECT_EQ(request.find("s3cret-b") != std::string::npos, with_headers) << request;
    const std::size_t warning = log.find("telemetry.headers_withheld");
    EXPECT_EQ(warning == std::string::npos, with_headers) << log;
    if (!with_headers) {
      EXPECT_EQ(log.find("telemetry.headers_withheld", warning + 1), std::string::npos) << log;
    }
    EXPECT_EQ(log.find("s3cret"), std::string::npos) << log;
  }

  std::string log;
};

TEST_F(OtelHeadersTest, ReachACollectorOnOnesOwnNetwork) {
  Collector collector;
  set("OTEL_EXPORTER_OTLP_ENDPOINT", "HTTP://127.0.0.1:" + collector.port() + "/");
  expect_sent(send_a_span(collector), true);
}

TEST_F(OtelHeadersTest, AreNotSentInClearTextToOthers) {
  Collector collector;
  set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://0x7f000001:" + collector.port());
  expect_sent(send_a_span(collector), false);
}

TEST_F(OtelHeadersTest, APasswordInTheUrlDoesNotHideTheHostAndIsNotSent) {
  Collector collector;
  set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://10.0.0.1:s3cret@x@0x7f000001:" + collector.port());
  expect_sent(send_a_span(collector), false);
}

TEST_F(OtelHeadersTest, AreNotSentToTheDefaultDashboard) {
  Collector collector(kDefaultPort);
  if (!collector.listening) {
    GTEST_SKIP() << "port 4318 is in use";
  }
  expect_sent(send_a_span(collector), false);
}

TEST_F(OtelHeadersTest, OfAnotherTracesCollectorAreNotSentHere) {
  Collector collector;
  set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:" + collector.port());
  set("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://otlp.example.com/v1/traces");
  expect_sent(send_a_span(collector), false);
}

// libcurl takes the proxy from the environment, also for the kernel's own network.
TEST_F(OtelHeadersTest, AreNotShownToAProxy) {
  for (const char* name : {"http_proxy", "all_proxy", "ALL_PROXY"}) {
    Collector proxy;
    set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1");
    set(name, "http://127.0.0.1:" + proxy.port());
    expect_sent(send_a_span(proxy), false, "POST http://127.0.0.1:1/v1/traces");
    unsetenv(name);
  }
}

TEST_F(OtelHeadersTest, AreHiddenFromAProxyByTls) {
  Collector proxy;
  set("OTEL_EXPORTER_OTLP_ENDPOINT", "https://127.0.0.1:1");
  set("all_proxy", "http://127.0.0.1:" + proxy.port());
  const std::string request = send_a_span(proxy);
  EXPECT_EQ(request.rfind("CONNECT 127.0.0.1:1 ", 0), 0u) << request;
  EXPECT_EQ(request.find("s3cret"), std::string::npos) << request;
  EXPECT_EQ(log.find("headers_withheld"), std::string::npos) << log;
}

TEST_F(OtelHeadersTest, NoneSetMeansNoWarning) {
  Collector collector;
  set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://0x7f000001:" + collector.port());
  set("OTEL_EXPORTER_OTLP_HEADERS", "");  // as the deploy launch does
  set("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "");
  EXPECT_NE(send_a_span(collector), "");
  EXPECT_EQ(log.find("headers_withheld"), std::string::npos) << log;
}

// opentelemetry-cpp 1.16.1 would end the process at the first span.
TEST_F(OtelHeadersTest, AnAddressTheSdkCannotParseMeansNoTraces) {
  for (const char* endpoint : {"http://[::1]:4318",
                               "https://[2001:db8::1]:4318",
                               "http://[::1]",
                               "[::1]:4318",
                               "http://::1",
                               "http://s3cret:x@[::1]:4318",
                               "http://s3cret?x@127.0.0.1:1",
                               "https://s3cret#x@127.0.0.1:1",
                               "http://u:s3cret/x@127.0.0.1:1",
                               "https://127.0.0.1:1?mail=s3cret@otlp.example",
                               "http://127.0.0.1:",
                               "http://127.0.0.1:s3cret",
                               "http://127.0.0.1:4318x",
                               "http://127.0.0.1:-1",
                               "http://127.0.0.1: 4318",
                               "http://127.0.0.1:0",
                               "http://127.0.0.1:65536",
                               "http://127.0.0.1:99999999999",
                               "http://127.0.0.1:4318:4318",
                               "http://127.0.0.1/a:b",
                               "http://127.0.0.1?a=b:c",
                               "https:127.0.0.1",
                               "127.0.0.1:4318/x://y:z",
                               "http://",
                               "http:///",
                               ":4318",
                               " ",
                               "grpc://127.0.0.1:4318",
                               "dns:///127.0.0.1:4318"}) {
    set("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint);
    testing::internal::CaptureStderr();
    EXPECT_FALSE(otel::initialize_tracing()) << endpoint;
    auto span = otel::tracer()->StartSpan(otel::kSafetyCheckSpanName);
    EXPECT_FALSE(span->GetContext().IsValid()) << endpoint;
    span->End();
    otel::shutdown_tracing();
    log = testing::internal::GetCapturedStderr();
    const std::size_t warning = log.find("telemetry.");
    EXPECT_EQ(log.find("telemetry.endpoint_unusable"), warning) << log;
    EXPECT_NE(warning, std::string::npos) << endpoint;
    EXPECT_EQ(log.find("telemetry.", warning + 1), std::string::npos) << log;
    EXPECT_EQ(log.find("s3cret"), std::string::npos) << log;
  }
}

TEST_F(OtelHeadersTest, AnAddressTheSdkCanParseIsUsed) {
  for (const char* endpoint : {"http://127.0.0.1:1", "http://127.0.0.1:65535/a:b", "127.0.0.1:1",
                               "http://127.0.0.1:1?a=b:c", "http://u:p@127.0.0.1:1"}) {
    set("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint);
    EXPECT_TRUE(otel::initialize_tracing()) << endpoint;
    otel::tracer()->StartSpan(otel::kSafetyCheckSpanName)->End();
    otel::shutdown_tracing();
    otel::tracer()->StartSpan(otel::kSafetyCheckSpanName)->End();  // after the shutdown too
  }
}

TEST(MayCarryHeaders, WithTlsOrOnOnesOwnNetwork) {
  for (const char* url :
       {"https://otlp.example.com", "https://8.8.8.8:4318/v1/traces", "http://otelcol:4318",
        "otelcol:4318", "http://localhost", "http://otel.LOCALHOST:4318", "http://127.0.0.2",
        "http://10.1.2.3:4318/v1/traces", "http://172.31.0.1", "http://192.168.1.20",
        "http://169.254.1.1", "http://0.0.0.0:4318", "http://[::1]:4318", "http://[::]",
        "http://[fd00::1]:4318", "http://[fe80::1%25eth0]:4318", "http://[::ffff:10.0.0.1]"}) {
    EXPECT_TRUE(otel::may_carry_headers(url)) << url;
  }
}

TEST(MayCarryHeaders, NotInClearTextToOthersOrWhereTheAddressCannotBeRead) {
  for (const char* url : {"http://otlp.example.com:4318",
                          "otlp.example.com:4318",
                          "http://8.8.8.8",
                          "http://172.32.0.1",
                          "http://192.169.0.1",
                          "http://100.64.0.1",
                          "http://134744072",
                          "http://0x8080808",
                          "http://0X8080808",
                          "http://10.1",
                          "http://010.0.0.1",
                          "http://[2001:db8::1]:4318",
                          "http://[2002:808:808::1]",
                          "http://[::ffff:8.8.8.8]",
                          "http://[::1",
                          "http://[::1]x",
                          "http://[otelcol]",
                          "http://::1",
                          "http://localhost.",
                          "http://evil.com?.localhost",
                          "http://otelcol?@evil.com",
                          "http://otelcol:",
                          "http://",
                          "",
                          "http:///v1/traces",
                          "http://otelcol:4318x",
                          "http://10.0.0.1\\@evil.com",
                          "http://user@otelcol",
                          "grpc://otelcol:4317",
                          "dns:///otelcol:4317",
                          "otelcol/x://evil.com",
                          "https:evil.com",
                          " https://otlp.example.com",
                          "http://\xc3\xa9"}) {
    EXPECT_FALSE(otel::may_carry_headers(url)) << url;
  }
}

}  // namespace
