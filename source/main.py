import pathlib

import matplotlib.pyplot as plt
import numpy as np
import slangpy as spy

SHADERS_DIR = "shaders"
SEED = 7

CURRENT_PATH = pathlib.Path(__file__)
PROJECT_PATH = CURRENT_PATH.parent.parent
SHADERS_PATH = PROJECT_PATH / SHADERS_DIR

rng = np.random.default_rng(SEED)

# Create a SlangPy device; it will look in the local folder for any Slang includes
device = spy.create_device(
    include_paths=[SHADERS_PATH.absolute()],
)

# Load the albedo_recovery module
module = spy.Module.load_from_file(
    device=device,
    path="albedo_recovery.slang",
)

# Create the data
DATASET_SIZE = 1024

NdotL = rng.random(size=(DATASET_SIZE,), dtype=np.float32)

albedo = 0.8
light_intensity = 1.0

targets = module.intensity(
    albedo=albedo,
    light_intensity=light_intensity,
    ndotl=NdotL,
    _result="numpy",
)


def mse_finite_difference_gradients(weights: spy.Tensor, input, reference, epsilon):
    squared_error = module.squared_error(weights, input, reference, _result="numpy")
    loss = np.mean(squared_error, axis=0)

    values = module.dif_squared_error(weights, input, reference, epsilon, _result="numpy")
    losses_plus, losses_minus = np.mean(values, axis=0)

    gradient = (losses_plus - losses_minus) / (2 * epsilon)

    return loss, gradient


def mse_gradients(weights: spy.Tensor, input, reference):
    squared_error = module.squared_error(weights, input, reference, _result="numpy")
    loss = np.mean(squared_error, axis=0)

    derived_errors = module.derived_squared_error(weights, input, reference, _result="numpy")
    gradient = np.mean(derived_errors, axis=0)

    return loss, gradient


def update_weights(weights: spy.Tensor, gradient, learning_rate):
    return module.update_weight(weights, gradient, learning_rate, _result="tensor")


loss_history = []

epsilon = 0.001
learning_rate = 0.95

weights = spy.Tensor.from_numpy(device, np.array([0.1, 0.9], dtype=np.float32))

use_derivate = True

for _ in range(0, 30):
    if not use_derivate:
        loss, gradient = mse_finite_difference_gradients(
            weights=weights,
            input=NdotL,
            reference=targets,
            epsilon=epsilon,
        )
    else:
        loss, gradient = mse_gradients(
            weights=weights,
            input=NdotL,
            reference=targets,
        )

    weights = update_weights(weights, gradient, learning_rate=learning_rate)
    loss_history.append(loss)

predictions = module.intensity(
    albedo=weights[0],
    light_intensity=weights[1],
    ndotl=NdotL,
    _result="numpy",
)

order = np.argsort(NdotL)

fig, (ax_loss, ax_comp) = plt.subplots(1, 2, figsize=(10, 4))

ax_loss.plot(loss_history)
ax_loss.set_title("Loss")
ax_loss.set_xlabel("Iteration")

ax_comp.scatter(NdotL, targets, s=8, alpha=0.4, label="Targets")
ax_comp.plot(NdotL[order], predictions[order], color="tab:orange", label="Predictions")
ax_comp.set_title("Intensities")
ax_comp.set_xlabel("Input")
ax_comp.legend()

plt.tight_layout()
plt.show()
