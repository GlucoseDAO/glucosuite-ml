"""ingredients() reads the model's JSON answer whatever text or stray braces surround it."""
import json
import unittest

from food_ingredients_table import ingredients

LIST = {"ingredients": [{"name": "Melon", "grams": 103.0}, {"name": " Rice ", "grams": "80"}]}
WANT = [("melon", 103.0), ("rice", 80.0)]


class IngredientsTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(ingredients(json.dumps(LIST)), WANT)

    def test_stray_brace_after(self):
        # Food-R1 ends its lists "]} }": the greedy match lost these answers whole
        self.assertEqual(ingredients(json.dumps(LIST) + " }"), WANT)
        self.assertEqual(ingredients("<think>a {guess}</think>\n" + json.dumps(LIST) + "} }"), WANT)

    def test_last_ingredients_object_wins(self):
        first = {"ingredients": [{"name": "draft", "grams": 1}]}
        text = json.dumps(first) + "\nfinal answer: " + json.dumps(LIST) + "\n{\"note\": 1}"
        self.assertEqual(ingredients(text), WANT)

    def test_boba_portion_g(self):
        self.assertEqual(ingredients('{"ingredients": [{"name": "Egg", "portion_g": 50}]}'), [("egg", 50.0)])

    def test_bad_items_skipped(self):
        text = '{"ingredients": [{"name": "a"}, "b", {"name": "c", "grams": "x"}, {"name": "d", "grams": 2}]}'
        self.assertEqual(ingredients(text), [("d", 2.0)])

    def test_no_answer_is_none(self):
        for text in ("", "no json here", '{"carbs_g": 40}', '{"ingredients": "rice"}', '{"ingredients": [ '):
            self.assertIsNone(ingredients(text), text)

    def test_empty_list_is_empty_not_none(self):
        self.assertEqual(ingredients('{"ingredients": []} }'), [])


if __name__ == "__main__":
    unittest.main()
