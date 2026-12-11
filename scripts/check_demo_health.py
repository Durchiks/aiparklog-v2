"""Check the public local demo health endpoint without sending a photograph."""
import argparse
import json
from urllib.error import URLError
from urllib.request import urlopen


def check_health(port=8765, timeout=5):
    if not 1 <= port <= 65535:
        raise ValueError('Port must be between 1 and 65535')
    if not 0 < timeout <= 30:
        raise ValueError('Timeout must be greater than 0 and at most 30 seconds')
    # CLI не принимает произвольный URL: проверяется только локальное приложение.
    with urlopen(f'http://127.0.0.1:{port}/api/health', timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get('ok') is not True:
        raise ValueError('Demo did not report a healthy state')
    if payload.get('mode') != 'upload-only' or payload.get('models') != 3:
        raise ValueError('Unexpected public demo contract')
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--timeout', type=float, default=5)
    args = parser.parse_args(argv)
    try:
        result = check_health(args.port, args.timeout)
    except (OSError, URLError, ValueError):
        print('DEMO_HEALTH_FAILED: check the local server and selected port')
        return 1
    print('DEMO_HEALTH_OK: ' + json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
