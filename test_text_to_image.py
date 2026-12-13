import unittest

import torch

from train_text_to_image import (Diffusion, choose_caption, guidance, matched_prompt_scores,
                                 split_by_image, timestep_grid)


class TextToImageTests(unittest.TestCase):
    def test_split_keeps_all_captions_for_each_image_together(self):
        rows = [{'id': 1, 'captions': ['a dog', 'a pet']}, {'id': 2, 'captions': ['a car']},
                {'id': 3, 'captions': ['a ship']}, {'id': 4, 'captions': ['a bus']}]
        train, heldout = split_by_image(rows, count=2, seed=42)
        self.assertEqual(len(train), 2)
        self.assertEqual(len(heldout), 2)
        self.assertFalse({row['id'] for row in train} & {row['id'] for row in heldout})
        self.assertEqual((train, heldout), split_by_image(rows, count=2, seed=42))

    def test_caption_sampling_supports_unconditional_guidance(self):
        self.assertEqual(choose_caption(['a dog', 'a pet'], index=3, dropout_draw=0.01, dropout=0.1), '')
        self.assertEqual(choose_caption(['a dog', 'a pet'], index=3, dropout_draw=0.91, dropout=0.1), 'a pet')

    def test_forward_noise_is_invertible_given_true_epsilon(self):
        process = Diffusion('cpu')
        clean = torch.randn(2, 4, 8, 8)
        noise = torch.randn_like(clean)
        time = torch.tensor([0, 999])
        torch.testing.assert_close(process.predict_clean(process.add_noise(clean, noise, time), noise, time), clean)

    def test_ddim_has_strictly_decreasing_timesteps_and_finishes_at_zero(self):
        grid = timestep_grid(40)
        self.assertEqual((len(grid), grid[0], grid[-1]), (40, 999, 0))
        self.assertTrue(all(a > b for a, b in zip(grid, grid[1:])))

    def test_guidance_scale_zero_and_one_have_expected_meaning(self):
        predictions = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(4, 1)
        torch.testing.assert_close(guidance(predictions, 0.0), torch.tensor([[1.0], [2.0]]))
        torch.testing.assert_close(guidance(predictions, 1.0), torch.tensor([[3.0], [4.0]]))
        torch.testing.assert_close(guidance(predictions, 2.0), torch.tensor([[5.0], [6.0]]))

    def test_paired_alignment_does_not_confuse_swapped_prompts(self):
        image = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        aligned, foil = matched_prompt_scores(image, image, torch.tensor([1, 0]))
        torch.testing.assert_close(aligned, torch.ones(2))
        torch.testing.assert_close(foil, torch.zeros(2))


if __name__ == '__main__':
    unittest.main()
