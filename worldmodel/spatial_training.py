"""Training and measurement for the spatial sensory-grounding objective."""

from time import perf_counter

import torch

from .spatial_sensory import grounding_loss, sensory_statistics
from .train import latent_diagnostics

LOSS_WEIGHTS = {
    "predictionLoss": 1., "sigregLoss": .1, "actualGroundingLoss": .25, "predictionGroundingLoss": .25,
}


def gradient_contributions(model, components):
    parameter_sets = {
        "tactileTrunk": list(model.samples.parameters()),
        "targetEncoder": [*model.target.parameters(), *model.embedding.parameters()],
        "predictor": list(model.predict.parameters()),
        "sharedDecoder": list(model.sensory_decoder.parameters()),
    }
    parameters = [parameter for group in parameter_sets.values() for parameter in group]
    measurements = {}
    for name, loss in components.items():
        grads = iter(torch.autograd.grad(LOSS_WEIGHTS[name] * loss, parameters, retain_graph=True, allow_unused=True))
        measurements[name] = {}
        for group, members in parameter_sets.items():
            squared = sum(grad.detach().square().sum().item() for grad in (next(grads) for _ in members)
                          if grad is not None)
            measurements[name][group] = squared ** .5
    return measurements


def grounded_epoch(model, regularizer, loader, positive_weights, optimizer=None, generator=None, instrument=False):
    model.train(optimizer is not None)
    start = perf_counter()
    count = 0
    losses = dict.fromkeys(LOSS_WEIGHTS, 0.)
    latent_values, gradients = [], []
    targets, masks, actual_senses, predicted_senses = [], [], [], []
    contribution = None
    with torch.set_grad_enabled(optimizer is not None):
        for index, batch in enumerate(loader):
            prediction, latent = model(batch)
            score = batch.score & batch.valid
            predicted, actual = prediction[score], latent[:, 1:][score]
            target, mask = (value[score] for value in batch.grounding)
            actual_readout, predicted_readout = model.sensory_decoder(actual), model.sensory_decoder(predicted)
            latent_mask = torch.zeros_like(batch.present)
            latent_mask[:, :-1] |= score
            latent_mask[:, 1:] |= score
            components = {
                "predictionLoss": (predicted - actual).square().mean(),
                "sigregLoss": regularizer(latent, latent_mask & batch.present, generator),
                "actualGroundingLoss": grounding_loss(actual_readout, target, mask, positive_weights),
                "predictionGroundingLoss": grounding_loss(predicted_readout, target, mask, positive_weights),
            }
            loss = sum(LOSS_WEIGHTS[name] * value for name, value in components.items())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite spatial grounding objective.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if instrument and index == 0:
                    contribution = gradient_contributions(model, components)
                loss.backward()
                gradients.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True).item())
                optimizer.step()
            else:
                targets.append(target)
                masks.append(mask)
                actual_senses.append(model.sensory_decoder.readout(actual))
                predicted_senses.append(model.sensory_decoder.readout(predicted))
            n = len(actual)
            for name, value in components.items():
                losses[name] += value.item() * n
            count += n
            latent_values.append(actual.detach())
    stats = {name: value / count for name, value in losses.items()}
    stats.update(transitions=count, transitionsPerSecond=count / (perf_counter() - start),
                 **latent_diagnostics(torch.cat(latent_values)))
    stats["totalLoss"] = sum(LOSS_WEIGHTS[name] * stats[name] for name in LOSS_WEIGHTS)
    if gradients:
        stats.update(gradientNorm=sum(gradients) / len(gradients), maxGradientNorm=max(gradients))
    if contribution is not None:
        stats["firstBatchWeightedGradientNorms"] = contribution
    if optimizer is None:
        target, applicable = torch.cat(targets), torch.cat(masks)
        stats["unweightedSensory"] = {
            "actual": sensory_statistics(target, torch.cat(actual_senses), applicable),
            "jepa": sensory_statistics(target, torch.cat(predicted_senses), applicable),
        }
    return stats
