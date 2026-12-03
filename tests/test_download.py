import unittest

import httpx

from drivesearch.__main__ import retry_delay


class DownloadTest(unittest.TestCase):
    def test_retry_after_overrides_exponential_backoff(self):
        retry_later = httpx.Response(429, headers={"Retry-After": "75"})
        self.assertEqual(retry_delay(retry_later, 0), 75)
        self.assertEqual(retry_delay(httpx.Response(429), 1), 80)
        self.assertEqual(retry_delay(None, 4), 240)
