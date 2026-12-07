import re
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import app


class NavigationParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_navigation = False
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'nav' and attrs.get('aria-label') == 'Configuration pages':
            self.in_navigation = True
        if tag == 'a' and self.in_navigation:
            self.links.append(attrs)

    def handle_endtag(self, tag):
        if tag == 'nav':
            self.in_navigation = False


class TestSharedNavigation(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_every_page_links_to_all_pages_and_marks_only_itself_current(self):
        for path in ('/', '/data', '/experiment', '/review', '/about'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                parser = NavigationParser()
                parser.feed(response.get_data(as_text=True))
                self.assertEqual([link['href'] for link in parser.links], ['/', '/data', '/experiment', '/review', '/about'])
                self.assertEqual([link['href'] for link in parser.links
                                  if link.get('aria-current') == 'page'], [path])
                for link in parser.links:
                    self.assertEqual(self.client.get(link['href']).status_code, 200)

    def test_information_page_lists_team_member_names(self):
        page = self.client.get('/about').get_data(as_text=True)
        team_list = re.search(r'<ul class="team-list"[^>]*>(.*?)</ul>', page, re.S)
        self.assertIsNotNone(team_list)
        names = re.findall(r'<li[^>]*>\s*(.*?)\s*</li>', team_list.group(1), re.S)
        self.assertTrue(names, 'List at least one team member.')
        self.assertTrue(all(names), 'A team member name is blank.')
        # Fails until every placeholder in templates/about.html is replaced.
        self.assertNotIn('Replace with team member name', page)

    def test_experiment_has_a_form_and_accepts_submissions(self):
        page = self.client.get('/experiment').get_data(as_text=True)
        self.assertIn('Experiment Configuration', page)
        self.assertIn('<form', page)
        self.assertNotIn('This configuration page is in progress.', page)
        self.assertEqual(self.client.post('/experiment', data={}).status_code, 200)

    def test_network_submission_keeps_shared_navigation(self):
        response = self.client.post('/', data={
            'input_shape': '34', 'hidden_units': '64,32',
            'hidden_activation': 'elu', 'output_shape': '1',
            'output_activation': 'linear',
        })
        page = response.get_data(as_text=True)
        self.assertIn('--network_type=fully_connected', page)
        parser = NavigationParser()
        parser.feed(page)
        self.assertEqual(len(parser.links), 5)
        self.assertEqual(parser.links[0].get('aria-current'), 'page')