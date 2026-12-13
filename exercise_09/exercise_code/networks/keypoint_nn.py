"""Models for facial keypoint detection"""

import torch
import torch.nn as nn

class KeypointModel(nn.Module):
    """Facial keypoint detection model"""
    def __init__(self, hparams):
        """
        Initialize your model from a given dict containing all your hparams
        Warning: Don't change the method declaration (i.e. by adding more
            arguments), otherwise it might not work on the submission server
            
        """
        super().__init__()
        self.hparams = hparams
        
        ########################################################################
        # TODO: Define all the layers of your CNN, the only requirements are:  #
        # 1. The network takes in a batch of images of shape (Nx1x96x96)       #
        # 2. It ends with a linear layer that represents the keypoints.        #
        # Thus, the output layer needs to have shape (Nx30),                   #
        # with 2 values representing each of the 15 keypoint (x, y) pairs      #
        #                                                                      #
        # Some layers you might consider including:                            #
        # maxpooling layers, multiple conv layers, fully-connected layers,     #
        # and other layers (such as dropout or batch normalization) to avoid   #
        # overfitting.                                                         #
        #                                                                      #
        # We would truly recommend to make your code generic, such as you      #
        # automate the calculation of the number of parameters at each layer.  #
        # You're going probably try different architectures, and that will     #
        # allow you to be quick and flexible.                                  #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # Keypoint detection here is plain REGRESSION: image in, 30 numbers out
        # (15 keypoints x (x, y), each in [-1, 1]). The net has two parts:
        #   a) a conv "feature extractor": blocks of Conv -> (BatchNorm) -> ReLU
        #      -> MaxPool. Each pool halves H and W, each block usually doubles
        #      the channels: 1x96x96 -> 32x48x48 -> 64x24x24 -> 128x12x12
        #      -> 256x6x6. Early blocks see edges, late blocks see eyes/mouth.
        #   b) a fully connected "head": Flatten -> Linear -> ReLU -> Dropout
        #      -> Linear(..., 30).
        # The conv part has few params (weights are shared over the image); the
        # first Linear after Flatten is where the params explode, so keep the
        # feature map small (6x6 or smaller) before flattening.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   channels = hparams.get("channels", [32, 64, 128, 256])
        #   layers, in_ch = [], 1
        #   for out_ch in channels:
        #       layers += [Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        #                  BatchNorm2d(out_ch), ReLU(), MaxPool2d(2)]
        #       in_ch = out_ch
        #   self.features = nn.Sequential(*layers)
        #
        #   # let torch compute the flatten size instead of doing it by hand:
        #   with torch.no_grad():
        #       n_flat = self.features(torch.zeros(1, 1, 96, 96)).numel()
        #
        #   self.head = nn.Sequential(
        #       nn.Flatten(),
        #       nn.Linear(n_flat, hidden), nn.ReLU(), nn.Dropout(p),
        #       nn.Linear(hidden, 30),
        #       [nn.Tanh()]        # optional, see below
        #   )
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - The server rebuilds the model as KeypointModel(hparams) and then loads
        #   the state_dict. So EVERY architecture choice must come from hparams
        #   (or be hard-coded), and hparams must only hold plain values (ints,
        #   floats, lists, strings). No device, no optimizer object in there.
        # - Limits: < 5 Mio params, < 20 MB file. With 256x6x6 = 9216 flat
        #   features, Linear(9216, 256) alone is 2.4 Mio params: fine, but
        #   Linear(9216, 1024) (9.4 Mio) is not. Shrink with one more pool or
        #   fewer channels if the ParamCountTest fails.
        # - padding=1 with kernel_size=3 keeps H, W unchanged, so only the
        #   pools change the size: 96 / 2^4 = 6. Without padding the sizes shrink
        #   by 2 per conv and the dummy-forward trick above saves you the math.
        # - Targets are in [-1, 1]. A final Tanh enforces that range; a plain
        #   Linear also works (MSE pulls it there anyway). Try both.
        # - Do NOT use LazyLinear: its params are uninitialized until the first
        #   forward, which breaks counting / saving.
        # - Dropout in the head (p ~ 0.2-0.5) is the main regularizer; the
        #   train set has only ~1.5k images, so overfitting comes quickly.

        channels = hparams.get("channels", [32, 64, 128, 256])
        hidden = hparams.get("hidden", 256)
        dropout = hparams.get("dropout", 0.3)

        layers, in_ch = [], 1
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, 96, 96)).numel()

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(n_flat, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 30),
            nn.Tanh(),
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def forward(self, x):
        
        # check dimensions to use show_keypoint_predictions later
        if x.dim() == 3:
            x = torch.unsqueeze(x, 0)
        ########################################################################
        # TODO: Define the forward pass behavior of your model                 #
        # for an input image x, forward(x) should return the                   #
        # corresponding predicted keypoints.                                   #
        # NOTE: what is the required output size?                              #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # Just push x through the two parts from __init__. The required output
        # is (N, 30). The notebook later does .view(15, 2) / .view(-1, 15, 2)
        # itself, so do NOT reshape to (N, 15, 2) here.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   x = self.features(x)   # (N, 1, 96, 96) -> (N, 256, 6, 6)
        #   x = self.head(x)       # Flatten -> ... -> (N, 30)
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - The method ends with `return x`, so assign the result back to x.
        # - The unsqueeze above turns a single image (1, 96, 96) into a batch
        #   (1, 1, 96, 96); keep it, show_keypoint_predictions relies on it.
        # - Flatten with nn.Flatten() or x.view(x.size(0), -1), never
        #   x.view(-1): that would merge the batch dimension away.
        # - Dropout / BatchNorm behave differently in train and eval mode:
        #   call model.train() before training and model.eval() before scoring.

        x = self.features(x)
        x = self.head(x)

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
        return x


class DummyKeypointModel(nn.Module):
    """Dummy model always predicting the keypoints of the first train sample"""
    def __init__(self):
        super().__init__()
        self.prediction = torch.tensor([[
            0.4685, -0.2319,
            -0.4253, -0.1953,
            0.2908, -0.2214,
            0.5992, -0.2214,
            -0.2685, -0.2109,
            -0.5873, -0.1900,
            0.1967, -0.3827,
            0.7656, -0.4295,
            -0.2035, -0.3758,
            -0.7389, -0.3573,
            0.0086, 0.2333,
            0.4163, 0.6620,
            -0.3521, 0.6985,
            0.0138, 0.6045,
            0.0190, 0.9076,
        ]])

    def forward(self, x):
        return self.prediction.repeat(x.size()[0], 1, 1, 1)
