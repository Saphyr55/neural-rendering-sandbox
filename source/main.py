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

dataset = module.intensity(
    albedo=albedo,
    ndotl=NdotL,
    _result="numpy",
)


def mse_gradients(weights, model, reference, epsilon):
    values = module.dif_squared_error(weights, model, reference, epsilon, _result="numpy")
    loss, left, right = np.mean(values, axis=0)
    return loss, (left - right) / (2 * epsilon)


def update_weights(weights, gradients, learning_rate):
    return weights - learning_rate * gradients


loss_history = []

epsilon = 0.001
learning_rate = 0.95

weights = np.array([0.3], dtype=np.float32)

for _ in range(0, 30):
    loss, gradients = mse_gradients(weights, model=NdotL, reference=dataset, epsilon=epsilon)
    weights = update_weights(weights, gradients, learning_rate=learning_rate)
    loss_history.append(loss)

intensities = module.intensity(
    albedo=weights,
    ndotl=NdotL,
    _result="numpy",
)

order = np.argsort(NdotL)

fig, (ax_loss, ax_comp) = plt.subplots(1, 2, figsize=(10, 4))

ax_loss.plot(loss_history)
ax_loss.set_title("Loss")
ax_loss.set_xlabel("Itération")

ax_comp.scatter(NdotL, dataset, s=8, alpha=0.4, label="Données")
ax_comp.plot(NdotL[order], intensities[order], color="tab:orange", label="Prédiction")
ax_comp.set_title("Intensités")
ax_comp.set_xlabel("NdotL")
ax_comp.legend()

plt.tight_layout()
plt.show()
