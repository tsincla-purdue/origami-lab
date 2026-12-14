"""Fixed random features and float64 conjugate linear regression."""

import math

import torch

INFORMATION_GAIN = "information-gain"
LEARNING_PROGRESS = "learning-progress"
HABITUATED = "habituated-information-gain"
MECHANISMS = ("disagreement", INFORMATION_GAIN, LEARNING_PROGRESS, HABITUATED)


class Features:
    def __init__(self, state):
        self.state = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state.items()}

    @classmethod
    def fit(cls, states, actions, dimension=128, seed=17):
        if dimension < 2:
            raise ValueError("At least two features are needed, including the intercept.")
        inputs = torch.cat((states, actions), dim=-1).double()
        scale = inputs.std(0, unbiased=False)
        generator = torch.Generator().manual_seed(seed)
        return cls({
            "seed": seed,
            "mean": inputs.mean(0),
            "scale": torch.where(scale > 1e-8, scale, 1.),
            "projection": torch.randn(inputs.shape[-1], dimension - 1, dtype=torch.float64, generator=generator)
            / math.sqrt(inputs.shape[-1]),
            "bias": torch.randn(dimension - 1, dtype=torch.float64, generator=generator),
        })

    def __call__(self, states, actions):
        joint = torch.cat((states, actions), dim=-1).double()
        normalized = (joint - self.state["mean"]) / self.state["scale"]
        nonlinear = torch.tanh(normalized @ self.state["projection"] + self.state["bias"])
        return torch.nn.functional.pad(nonlinear, (1, 0), value=1.) / math.sqrt(nonlinear.shape[-1] + 1)


class Posterior:
    def __init__(self, state):
        self.A, self.B, self.G, self.M = (state[key].clone() for key in ("A", "B", "G", "M"))
        self.regularization = state["regularization"]
        self.noise = state["noiseVariance"]
        self.initial_count = state["initialCount"]
        self.count = state["count"]

    @classmethod
    def fit(cls, features, targets, regularization=1.):
        if not math.isfinite(regularization) or regularization <= 0 or not len(features):
            raise ValueError("Posterior initialization requires positive ridge and training data.")
        features = features.double()
        gram = features.T @ features
        precision = gram + regularization * torch.eye(gram.shape[0], dtype=gram.dtype)
        return cls({
            "A": precision, "B": features.T @ targets.double(), "G": gram / len(features),
            "M": torch.cholesky_inverse(torch.linalg.cholesky(precision)),
            "noiseVariance": 1., "regularization": regularization,
            "initialCount": len(features), "count": len(features),
        })

    @classmethod
    def prior(cls, dimension, outputs):
        """Isotropic unit-feature reference, without a fictitious observation."""
        eye = torch.eye(dimension, dtype=torch.float64)
        return cls(dict(A=eye, M=eye, G=eye / dimension,
                        B=eye.new_zeros(dimension, outputs), regularization=1.,
                        noiseVariance=1., initialCount=0, count=0))

    def state_dict(self):
        return {"A": self.A, "B": self.B, "G": self.G, "M": self.M, "noiseVariance": self.noise,
                "regularization": self.regularization, "initialCount": self.initial_count, "count": self.count}

    def diagnostics(self):
        eigenvalues = torch.linalg.eigvalsh(self.A)
        torch.linalg.cholesky(self.M)
        error = self.inverse_error()
        if error > 1e-7 or not math.isfinite(error):
            raise FloatingPointError(f"Bayesian inverse consistency error {error:.4g}.")
        return {
            "precisionConditionNumber": (eigenvalues[-1] / eigenvalues[0]).item(),
            "precisionSmallestEigenvalue": eigenvalues[0].item(), "inverseResidualMax": error,
            "referenceVariance": torch.sum(self.G * self.M).item(),
        }

    def inverse_error(self):
        residual = self.A @ self.M - torch.eye(self.A.shape[0], dtype=self.A.dtype)
        return residual.abs().max().item()

    def leverage(self, features):
        return ((features @ self.M) * features).sum(-1).clamp_min(0.)

    def scores(self, features):
        projected = features @ self.M
        leverage = (projected * features).sum(-1).clamp_min(0.)
        progress = ((projected @ self.G) * projected).sum(-1).clamp_min(0.) / (1 + leverage)
        return leverage, .5 * torch.log1p(leverage), progress

    def predict(self, features):
        return (features @ self.M) @ self.B

    def update(self, feature, target):
        direction = self.M @ feature
        contraction = torch.outer(direction, direction) / (1 + feature @ direction)
        self.A.add_(torch.outer(feature, feature))
        self.B.add_(torch.outer(feature, target.double()))
        self.M.sub_(contraction)
        self.count += 1
        if (self.count - self.initial_count) % 128 == 0:
            # Amortize cubic checks. Re-factor only if accumulated roundoff warrants it.
            error = self.inverse_error()
            if not math.isfinite(error) or error > 1e-9:
                self.M = torch.cholesky_inverse(torch.linalg.cholesky(self.A))
            self.diagnostics()


def context_signature(motor, mode, sense, action, motor_bin=.25, intensity_bin=.1):
    def position(point):
        return tuple(math.floor(point[axis] / motor_bin + 1e-10) for axis in ("x", "y"))

    def intensity(value):
        return math.floor(value / intensity_bin + 1e-10)

    if sense is None:
        tactile = ("initial",)
    else:
        landmark = sense.get("landmark")
        tactile = (
            "felt", sense["contact"], intensity(sense["proximity"]), sense["snapped"], sense["outcome"],
            (landmark["kind"], intensity(landmark["intensity"])) if landmark else None,
            tuple((event["kind"], event.get("contact"), event.get("outcome"), event.get("constraint"))
                  for event in sense["events"]),
            sense["omittedEvents"],
        )
    return position(motor), mode, tactile, action["action"], position(action["at"]) if "at" in action else None
