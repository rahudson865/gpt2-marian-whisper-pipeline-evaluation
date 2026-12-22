import unittest
from metrics import words,edit_metrics,generation_stats


class TestMetrics(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(words("You're barking, up the wrong tree!"),
                         ["you","are","barking","up","the","wrong","tree"])

    def test_exact(self):
        self.assertEqual(edit_metrics("Hello, world!","hello world")["edit_distance"],0)

    def test_substitution(self):
        result=edit_metrics("the blue cat","the black cat")
        self.assertEqual(result["substitutions"],1)
        self.assertAlmostEqual(result["normalized_word_edit_rate"],1/3)

    def test_insertion_deletion(self):
        self.assertEqual(edit_metrics("the cat","the black cat")["insertions"],1)
        self.assertEqual(edit_metrics("the black cat","the cat")["deletions"],1)

    def test_empty_reference(self):
        self.assertIsNone(edit_metrics("","one")["normalized_word_edit_rate"])

    def test_traceback_consistency(self):
        r=edit_metrics("you are barking up the wrong tree","you bark the wrong tree")
        self.assertEqual(r["edit_distance"],3)
        self.assertEqual(r["edit_distance"],r["substitutions"]+r["insertions"]+r["deletions"])

    def test_repeated_bigrams(self):
        r=generation_stats("cat ran cat ran")
        self.assertEqual(r["word_count"],4)
        self.assertEqual(r["type_token_ratio"],.5)
        self.assertEqual(r["repeated_bigram_occurrences"],1)

    def test_empty_generation(self):
        self.assertEqual(generation_stats("")["repeated_bigram_rate"],0)


if __name__=="__main__":
    unittest.main()
