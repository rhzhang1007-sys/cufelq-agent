"""正文为空、没有新闻、流故障和协商帧超限必须分别报告。无网络。"""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_news_bodies import diagnosis,frame_overflow


class BodyDiagnosisTest(unittest.TestCase):
    def test_empty_date_does_not_prove_body_available(self):
        self.assertEqual(diagnosis({'headers':{'stream_complete':True,'source_rows':0},
                                    'full_body':{'stream_complete':True,'source_rows':0}}),
                         'NO_NEWS_ON_DATE_CANNOT_VALIDATE_BODY')

    def test_valid_empty_body_is_not_a_broken_stream(self):
        headers = {'stream_complete':True,'source_rows':3}
        self.assertEqual(diagnosis({'headers':headers,'full_body':{'stream_complete':True,'source_rows':3,'nonempty_bodies':0}}),
                         'COURSE_BODY_READABLE_BUT_EMPTY')
        self.assertEqual(diagnosis({'headers':headers,'full_body':{'stream_complete':False,'status':'DATA_STREAM_INTERRUPTED'}}),
                         'HEADERS_AVAILABLE_BODY_CHANNEL_FAILED')

    def test_one_successful_body_projection_is_sufficient(self):
        self.assertEqual(diagnosis({'minimal_body':{'stream_complete':True,'source_rows':3,'nonempty_bodies':2}}),
                         'COURSE_BODY_AVAILABLE')

    def test_content_length_is_compared_to_negotiated_not_hardcoded_limit(self):
        attempt = {'protocol':{'frame_limit_bytes':5000000,'http_responses':[
            {'operation':'data.next','status':200,'content_encoding':'identity','content_length':5018005}]}}
        self.assertEqual(frame_overflow(attempt)['excess_bytes'],18005)
        attempt['protocol']['frame_limit_bytes']=6000000
        self.assertIsNone(frame_overflow(attempt))


if __name__ == '__main__':
    unittest.main()
