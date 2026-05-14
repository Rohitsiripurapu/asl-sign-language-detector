"""
model.py
PyTorch MLP for ASL hand sign classification.
Input:  63 features  (21 landmarks × x,y,z)
Output: 26 classes   (A–Z)
"""

import torch
import torch.nn as nn


class ASLClassifier(nn.Module):
    def __init__(self, input_size=63, hidden1=512, hidden2=256, hidden3=128, num_classes=26):
        super(ASLClassifier, self).__init__()

        self.net = nn.Sequential(
            # Block 1
            nn.Linear(input_size, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            # Block 2
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            # Block 3
            nn.Linear(hidden2, hidden3),
            nn.BatchNorm1d(hidden3),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),

            # Output
            nn.Linear(hidden3, num_classes)
        )

        # Weight init — better convergence than default
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)


def get_device():
    """Auto-detect best device: CUDA > CPU."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] Using {gpu_name} ({vram:.1f} GB VRAM)")
    else:
        device = torch.device('cpu')
        print("[CPU] CUDA not available, using CPU")
    return device


def load_model(model_path: str, device: torch.device) -> ASLClassifier:
    """Load trained model weights onto the right device."""
    model = ASLClassifier()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # TorchScript compile for faster inference on GPU
    if device.type == 'cuda':
        try:
            dummy = torch.zeros(1, 63).to(device)
            model = torch.jit.trace(model, dummy)
            print("[GPU] Model JIT-compiled for faster inference")
        except Exception:
            pass

    return model
