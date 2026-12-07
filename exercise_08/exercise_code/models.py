import torch
import torch.nn as nn
import numpy as np

class Encoder(nn.Module):

    def __init__(self, hparams, input_size=28 * 28, latent_dim=20):
        super().__init__()

        # set hyperparams
        self.latent_dim = latent_dim 
        self.input_size = input_size
        self.hparams = hparams
        self.encoder = None

        ########################################################################
        # TODO: Initialize your encoder!                                       #                                       
        #                                                                      #
        # Possible layers: nn.Linear(), nn.BatchNorm1d(), nn.ReLU(),           #
        # nn.Sigmoid(), nn.Tanh(), nn.LeakyReLU().                             # 
        # Look online for the APIs.                                            #
        #                                                                      #
        # Hint 1:                                                              #
        # Wrap them up in nn.Sequential().                                     #
        # Example: nn.Sequential(nn.Linear(10, 20), nn.ReLU())                 #
        #                                                                      #
        # Hint 2:                                                              #
        # The latent_dim should be the output size of your encoder.            # 
        # We will have a closer look at this parameter later in the exercise.  #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # The encoder compresses a flattened image (784 = 28*28 values) down to a
        # small latent vector (latent_dim = 20). Later it is used twice: as the
        # first half of the autoencoder AND as the feature extractor of the
        # classifier. So it must end with exactly latent_dim outputs.
        # A funnel of fully connected layers works well: 784 -> 256 -> 128 -> 20.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.encoder = nn.Sequential(
        #       Linear(input_size, h1), [BatchNorm1d(h1)], ReLU/LeakyReLU,
        #       Linear(h1, h2),         [BatchNorm1d(h2)], ReLU/LeakyReLU,
        #       Linear(h2, latent_dim)
        #   )
        #   (h1, h2 can come from hparams, e.g. hparams.get("n_hidden", 256))
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Use self.input_size / self.latent_dim, not hardcoded numbers: the
        #   notebook calls Encoder(hparams) with the defaults, later you may try
        #   other latent sizes.
        # - Activation after the LAST layer is optional. Leaving it linear keeps
        #   the latent space unconstrained (usually fine). A ReLU there can create
        #   "dead" latent dims that are always 0.
        # - Only Linear layers (no Conv): the decoder must mirror this net.
        # - BatchNorm1d needs batch_size > 1 in train mode. The labeled set is tiny,
        #   so with a small batch the last batch may have size 1 -> error. Either
        #   skip BN, or pick a batch size that divides the labeled set.
        # - Keep it small: with very few labeled images a huge encoder overfits.


        n_hidden = hparams.get("n_hidden", 256)
        self.encoder = nn.Sequential(
            nn.Linear(input_size, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.LeakyReLU(),
            nn.Linear(n_hidden, n_hidden // 2),
            nn.BatchNorm1d(n_hidden // 2),
            nn.LeakyReLU(),
            nn.Linear(n_hidden // 2, latent_dim),
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def forward(self, x):
        # feed x into encoder!
        return self.encoder(x)

class Decoder(nn.Module):

    def __init__(self, hparams, latent_dim=20, output_size=28 * 28):
        super().__init__()

        # set hyperparams
        self.hparams = hparams
        self.decoder = None

        ########################################################################
        # TODO: Initialize your decoder!                                       #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # The decoder is the mirror image of the encoder: it takes the latent
        # vector (20) and blows it back up to a full image (784). Together they
        # form the autoencoder; the decoder is thrown away after pretraining.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.decoder = nn.Sequential(
        #       Linear(latent_dim, h2), [BatchNorm1d(h2)], ReLU,
        #       Linear(h2, h1),         [BatchNorm1d(h1)], ReLU,
        #       Linear(h1, output_size),
        #       Sigmoid()          # output pixels in [0, 1]
        #   )
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Same hidden sizes as the encoder, in reverse order.
        # - Final activation must match the pixel range of the data: MNIST images
        #   are in [0, 1] here -> Sigmoid. (If the data were normalized to
        #   mean 0 / std 1, you would leave the output linear instead.)
        # - Do NOT put ReLU on the output: it is fine for pixels but gives no
        #   upper bound and kills gradients for negative pre-activations.


        n_hidden = hparams.get("n_hidden", 256)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, n_hidden // 2),
            nn.BatchNorm1d(n_hidden // 2),
            nn.LeakyReLU(),
            nn.Linear(n_hidden // 2, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.LeakyReLU(),
            nn.Linear(n_hidden, output_size),
            nn.Sigmoid(),
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def forward(self, x):
        # feed x into decoder!
        return self.decoder(x)


class Autoencoder(nn.Module):

    def __init__(self, hparams, encoder, decoder):
        super().__init__()
        # set hyperparams
        self.hparams = hparams
        # Define models
        self.encoder = encoder
        self.decoder = decoder
        self.device = hparams.get("device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.set_optimizer()

    def forward(self, x):
        reconstruction = None
        ########################################################################
        # TODO: Feed the input image to your encoder to generate the latent    #
        #  vector. Then decode the latent vector and get your reconstruction   #
        #  of the input.                                                       #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # Autoencoder = decoder(encoder(x)). The input x already arrives
        # flattened, shape (B, 784); the output has the same shape.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   latent         = self.encoder(x)        # (B, 20)
        #   reconstruction = self.decoder(latent)   # (B, 784)
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Don't flatten here; getReconstructions() and training_step() do it
        #   before calling forward.

        latent = self.encoder(x)
        reconstruction = self.decoder(latent)

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
        return reconstruction

    def set_optimizer(self):

        self.optimizer = None
        ########################################################################
        # TODO: Define your optimizer.                                         #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # The optimizer gets the list of parameters it is allowed to update and a
        # learning rate. self.parameters() automatically collects the weights of
        # encoder AND decoder, because both are registered as sub-modules.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.optimizer = torch.optim.Adam(self.parameters(),
        #                                     lr=self.hparams["learning_rate"],
        #                                     [weight_decay=self.hparams.get(...)])
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - The key name ("learning_rate" or "lr") must match what you put into
        #   the hparams dict in the notebook -> KeyError otherwise.
        # - Adam with lr ~1e-3 is a safe default; the notebook adds a StepLR
        #   scheduler on top, so you don't need one here.

        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams["learning_rate"],
            weight_decay=self.hparams.get("weight_decay", 0.0),
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def training_step(self, batch, loss_func):
        """
        This function is called for every batch of data during training. 
        It should return the loss for the batch.
        """
        loss = None
        ########################################################################
        # TODO:                                                                #
        # Complete the training step, similarly to the way it is shown in      #
        # train_classifier() in the notebook, following the deep learning      #
        # pipeline.                                                            #
        #                                                                      #
        # Hint 1:                                                              #
        # Don't forget to reset the gradients before each training step!       #
        #                                                                      #
        # Hint 2:                                                              #
        # Don't forget to set the model to training mode before training!      #
        #                                                                      #
        # Hint 3:                                                              #
        # Don't forget to reshape the input, so it fits fully connected layers.#
        #                                                                      #
        # Hint 4:                                                              #
        # Don't forget to move the data to the correct device!                 #                                     
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # One optimization step on one batch -- the same 3-stage pipeline as
        # train_classifier() in the notebook (forward, backward, step). Two
        # differences to the classifier:
        #   * the batch contains ONLY images (unlabeled data, no y)
        #   * the target is the input itself: loss = loss_func(reconstruction, X)
        #     (loss_func is nn.MSELoss, i.e. regression, not classification)
        # Unlike train_classifier(), the notebook's train_model() does NOT call
        # model.train(), so you have to do it here.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.train()
        #   self.optimizer.zero_grad()
        #   X = batch.to(self.device)
        #   X = X.view(X.shape[0], -1)              # (B, 1, 28, 28) -> (B, 784)
        #   reconstruction = self.forward(X)
        #   loss = loss_func(reconstruction, X)
        #   loss.backward()
        #   self.optimizer.step()
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - zero_grad BEFORE backward, otherwise gradients of all previous
        #   batches accumulate.
        # - Return the loss tensor (the notebook calls loss.item() on it).
        # - Don't write `images, labels = batch` -- there are no labels here.
        # - Flatten AFTER moving to device (order doesn't matter much, but X must
        #   be on the same device as the model's weights).


        self.train()
        self.optimizer.zero_grad()
        X = batch.to(self.device)
        X = X.view(X.shape[0], -1)
        reconstruction = self.forward(X)
        loss = loss_func(reconstruction, X)
        loss.backward()
        self.optimizer.step()

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
        return loss

    def validation_step(self, batch, loss_func):
        """
        This function is called for every batch of data during validation.
        It should return the loss for the batch.
        """
        loss = None
        ########################################################################
        # TODO:                                                                #
        # Complete the validation step, similraly to the way it is shown in    #
        # train_classifier() in the notebook.                                  #
        #                                                                      #
        # Hint 1:                                                              #
        # Here we don't supply as many tips. Make sure you follow the pipeline #
        # from the notebook.                                                   #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # Same as training_step, but only measure the loss: no gradients, no
        # weight update. Switching to eval() matters if you use BatchNorm/Dropout
        # (BN then uses its running statistics instead of the batch statistics).
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.eval()
        #   with torch.no_grad():
        #       X = batch.to(self.device).view(batch.shape[0], -1)
        #       reconstruction = self.forward(X)
        #       loss = loss_func(reconstruction, X)
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - NO zero_grad / backward / step here -- otherwise you train on the
        #   validation set.
        # - train_model() already wraps the call in torch.no_grad(); adding it
        #   here too is harmless and makes the method safe on its own.
        # - Because training_step calls self.train() again, alternating between
        #   the two is fine.


        self.eval()
        with torch.no_grad():
            X = batch.to(self.device)
            X = X.view(X.shape[0], -1)
            reconstruction = self.forward(X)
            loss = loss_func(reconstruction, X)

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
        return loss

    def getReconstructions(self, loader=None):

        assert loader is not None, "Please provide a dataloader for reconstruction"
        self.eval()
        self = self.to(self.device)

        reconstructions = []

        for batch in loader:
            X = batch
            X = X.to(self.device)
            flattened_X = X.view(X.shape[0], -1)
            reconstruction = self.forward(flattened_X)
            reconstructions.append(
                reconstruction.view(-1, 28, 28).cpu().detach().numpy())

        return np.concatenate(reconstructions, axis=0)


class Classifier(nn.Module):

    def __init__(self, hparams, encoder):
        super().__init__()
        # set hyperparams
        self.hparams = hparams
        self.encoder = encoder
        self.model = nn.Identity()
        self.device = hparams.get("device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        
        ########################################################################
        # TODO:                                                                #
        # Given an Encoder, finalize your classifier, by adding a classifier   #   
        # block of fully connected layers.                                     #                                                             
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # The classifier = (given) encoder + a small head on top. The encoder
        # outputs the latent vector (latent_dim = 20); the head maps it to 10
        # class scores (digits 0-9). forward() already chains encoder -> model,
        # so you only replace self.model (currently nn.Identity()).
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.model = nn.Sequential(
        #       Linear(self.encoder.latent_dim, h), ReLU, [Dropout(p)],
        #       Linear(h, 10)
        #   )
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Output = raw logits, NO Softmax at the end: nn.CrossEntropyLoss
        #   applies log-softmax internally. getAcc() uses argmax, which works on
        #   logits too.
        # - Input size must equal the encoder's output size -> read it from
        #   self.encoder.latent_dim instead of hardcoding 20.
        # - Keep the head small (one hidden layer or even a single Linear):
        #   there are only very few labeled images, a big head just memorizes them.
        # - Must be defined BEFORE self.set_optimizer() is called (it is, the
        #   call comes right after this block), otherwise the head's weights are
        #   not passed to the optimizer.


        n_hidden_cls = hparams.get("n_hidden_cls", 64)
        self.model = nn.Sequential(
            nn.Linear(self.encoder.latent_dim, n_hidden_cls),
            nn.LeakyReLU(),
            nn.Dropout(hparams.get("dropout", 0.2)),
            nn.Linear(n_hidden_cls, 10),
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

        self.set_optimizer()
        
    def forward(self, x):
        x = self.encoder(x)
        x = self.model(x)
        return x

    def set_optimizer(self):
        
        self.optimizer = None
        ########################################################################
        # TODO: Implement your optimizer. Send it to the classifier parameters #
        # and the relevant learning rate (from self.hparams)                   #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # Same as in the Autoencoder. self.parameters() contains encoder + head,
        # so the encoder is fine-tuned together with the head (= transfer
        # learning with fine-tuning).
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   self.optimizer = torch.optim.Adam(self.parameters(),
        #                                     lr=self.hparams["learning_rate"])
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Same hparams key as in the notebook cells (there are THREE hparams
        #   dicts: classifier, autoencoder, pretrained classifier -- each needs it).
        # - Extension: if the pretrained classifier overfits, try a smaller lr for
        #   the encoder than for the head (two parameter groups), or freeze the
        #   encoder first (requires_grad = False) and unfreeze later.


        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams["learning_rate"],
            weight_decay=self.hparams.get("weight_decay", 0.0),
        )

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def getAcc(self, loader=None):
        
        assert loader is not None, "Please provide a dataloader for accuracy evaluation"

        self.eval()
        self = self.to(self.device)
            
        scores = []
        labels = []

        for batch in loader:
            X, y = batch
            X = X.to(self.device)
            flattened_X = X.view(X.shape[0], -1)
            score = self.forward(flattened_X)
            scores.append(score.detach().cpu().numpy())
            labels.append(y.detach().cpu().numpy())

        scores = np.concatenate(scores, axis=0)
        labels = np.concatenate(labels, axis=0)

        preds = scores.argmax(axis=1)
        acc = (labels == preds).mean()
        return preds, acc
