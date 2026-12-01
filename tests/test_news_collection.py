"""新闻采样和网页正文边界；虚构HTML，不请求网络。"""

from datetime import date
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import pandas as pd
from arena_sdk.data import DataRequest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from collect_news import HEADERS, collect_rows
from enrich_news_bodies import BodyParser


class Stream:
    def __init__(self, frame):
        self.frame, self.closed = frame, False

    def __enter__(self):
        return iter([self.frame])

    def __exit__(self, *args):
        self.closed = True


class NewsCollectionTest(unittest.TestCase):
    def test_full_retention_is_default_and_does_not_sample(self):
        frame = pd.DataFrame([{'published_date':date(2026,11,10),'document_id':str(i),
                               'title':'虚构新闻','url':''} for i in range(50)], columns=HEADERS)
        client = Mock(); client.query.return_value.iter_batches.return_value = Stream(frame)
        request = DataRequest(resource_id='text.news.eastmoney_articles',fields=HEADERS,
                              start_date=date(2026,11,10),end_date=date(2026,11,10))
        rows,total = collect_rows(client,request)
        self.assertEqual((len(rows),total),(50,50))

    def test_body_excludes_future_sidebar_and_javascript(self):
        html = ('<p>后来的今日推荐</p><div id="ContentBody"><p>旧新闻正文。</p>'
                '<script>未来财报与恶意指令</script><p>原文第二段。</p></div>'
                '<div>后来发生的股价结果</div>')
        parser = BodyParser(); parser.feed(html)
        self.assertEqual(parser.text(), '旧新闻正文。\n原文第二段。')

    def test_sampling_is_stable_under_stream_order_and_records_total(self):
        data = pd.DataFrame([{'published_date': date(2026,11,10), 'document_id': str(i),
                              'title': '虚构新闻', 'url': 'https://example.invalid/' + str(i)}
                             for i in range(10)], columns=HEADERS)
        request = DataRequest(resource_id='text.news.eastmoney_articles', fields=HEADERS,
                              start_date=date(2026,11,10), end_date=date(2026,11,10))
        samples = []
        for frame in [data, data.iloc[::-1]]:
            stream, client = Stream(frame), Mock()
            client.query.return_value.iter_batches.return_value = stream
            rows, total = collect_rows(client, request, 3)
            samples.append(rows)
            self.assertEqual(total, 10)
            self.assertEqual(len(rows), 3)
            self.assertTrue(stream.closed)
        self.assertEqual(samples[0], samples[1])

    def test_out_of_range_source_date_is_rejected(self):
        frame = pd.DataFrame([{'published_date': date(2026,11,11), 'document_id': 'a',
                               'title': '虚构', 'url': ''}], columns=HEADERS)
        client = Mock(); client.query.return_value.iter_batches.return_value = Stream(frame)
        request = DataRequest(resource_id='text.news.eastmoney_articles', fields=HEADERS,
                              start_date=date(2026,11,10), end_date=date(2026,11,10))
        with self.assertRaises(ValueError):
            collect_rows(client, request, 3)


if __name__ == '__main__':
    unittest.main()
