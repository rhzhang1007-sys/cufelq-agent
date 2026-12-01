"""仅在本地研究时按课程新闻原链接读取正文；不属于线上 Agent 能力。"""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

from collect_news import write_json
from research_common import ROOT


class BodyParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth, self.skip, self.parts = 0, 0, []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if not self.depth:
            if values.get('id') == 'ContentBody':
                self.depth = 1
            return
        if tag not in {'br', 'img', 'hr', 'input', 'meta', 'link', 'source'}:
            self.depth += 1
        if tag in {'script', 'style'}:
            self.skip += 1
        if tag in {'p', 'br'}:
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if self.depth:
            if tag in {'script', 'style'} and self.skip:
                self.skip -= 1
            if tag not in {'br', 'img', 'hr', 'input', 'meta', 'link', 'source'}:
                self.depth -= 1
            if tag == 'p':
                self.parts.append('\n')

    def handle_data(self, value):
        if self.depth and not self.skip:
            self.parts.append(value)

    def text(self):
        return '\n'.join(line.strip() for line in ''.join(self.parts).splitlines() if line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--limit', type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.limit <= 12 or not args.source.resolve().is_relative_to(ROOT):
        parser.error('仅支持本项目来源，每次最多12条。')
    articles = []
    for path in sorted((args.source / 'headers').glob('*.json')):
        articles += json.loads(path.read_text())['records']
    selected, seen = [], set()
    for name in args.names:
        found = [r for r in articles if name in r['title']]
        if found:
            row = found[0]
            if row['document_id'] not in seen:
                selected.append(row); seen.add(row['document_id'])
    results = []
    # 不使用课程凭据、课程CA或登录cookie访问公网。
    with httpx.Client(timeout=18, follow_redirects=False, trust_env=False) as client:
        for article in selected[:args.limit]:
            address = urlsplit(article['url'])
            if address.hostname not in {'finance.eastmoney.com', 'stock.eastmoney.com', 'biz.eastmoney.com'}:
                continue
            url = urlunsplit(('https', address.netloc, address.path, '', ''))
            record = {**article, 'content_source': 'public_research_enrichment',
                      'historical_revision_verified': False}
            try:
                response = client.get(url)
                response.raise_for_status()
                if len(response.content) > 2_000_000:
                    raise ValueError('PAGE_TOO_LARGE')
                body = BodyParser(); body.feed(response.text)
                text = body.text()
                if len(text) < 60:
                    raise ValueError('ARTICLE_BODY_NOT_FOUND')
                record.update(content=text, enrichment_status='OK')
                print(f'原文研究补充成功：{article["document_id"]}，{len(text)}字。', flush=True)
            except Exception as exc:
                record.update(enrichment_status=type(exc).__name__)
                print(f'原文研究补充未完成：{article["document_id"]}，{type(exc).__name__}。', flush=True)
            results.append(record)
    write_json(args.source / 'public-research-bodies.json', {'records': results,
        'scope': '本地结构研究；非课程正文接口，不验证历史网页版本，不用于声称历史预测业绩'})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
