import unittest

import torch

from thermalvision.models import AdaptiveFusion, RGBTDetectionModel


class ModelTests(unittest.TestCase):
    def test_single_modal_backbone_weights_initialize_both_streams(self):
        from ultralytics import YOLO

        donor = YOLO("yolo11n.yaml").model
        with torch.no_grad():
            donor.model[0].conv.weight.fill_(0.125)
        model = RGBTDetectionModel(nc=1, fusion="concat").load_single_modal(donor)
        torch.testing.assert_close(model.model[0].conv.weight, donor.model[0].conv.weight)
        torch.testing.assert_close(model.ir_backbone[0].conv.weight, donor.model[0].conv.weight)

    def test_gate_weights_sum_and_both_inputs_receive_gradients(self):
        layer = AdaptiveFusion(8)
        a = torch.randn(2, 8, 4, 4, requires_grad=True)
        b = torch.randn_like(a, requires_grad=True)
        output, weights = layer(a, b, return_weights=True)
        torch.testing.assert_close(weights.sum(1), torch.ones(2, 4, 4))
        self.assertEqual(output.shape, a.shape)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())

    def test_rgbt_yolo_has_six_channel_forward_and_finite_loss_backward(self):
        model = RGBTDetectionModel(nc=1, fusion="adaptive").train()
        image = torch.rand(2, 6, 64, 64)
        batch = {
            "img": image,
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.zeros(2, 1),
            "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3], [0.5, 0.5, 0.2, 0.2]]),
        }
        loss, _ = model(batch)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(any(p.grad is not None for p in model.ir_backbone.parameters()))
        model.eval()
        with torch.no_grad():
            out = model(image)[0]
        self.assertEqual(out.shape[0:2], (2, 5))


if __name__ == "__main__":
    unittest.main()
