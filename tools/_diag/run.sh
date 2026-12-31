apt-get update -qq; apt-get install -y -qq --no-install-recommends ros-jazzy-rmw-fastrtps-cpp >/dev/null
export OPENRAL_TEST_ROS_LIVE=1; cd /workspace
for i in $(seq 7); do
  head -c 8 /dev/zero > /tmp/pubstate; rm -f /tmp/slow.txt
  .venv/bin/python -u tools/_diag/watch.py & w=$!
  .venv/bin/python -m pytest -q -p no:cacheprovider "tests/integration/test_large_cloud_transport_live.py::test_megabyte_clouds_cross_the_real_self_filter[4.0]" 2>&1 | grep -oE "[0-9]+ (passed|failed).*|publish_ms_max': [0-9.]+|SKIPPED.*|Error.*" | cut -c1-200 | sed "s/^/DIAG run $i /"
  cat /tmp/slow.txt 2>/dev/null; kill $w
done
