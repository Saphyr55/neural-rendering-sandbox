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
TARGETS_SIZE: int = 1024

NdotL = spy.Tensor.from_numpy(device, rng.random(size=(TARGETS_SIZE,), dtype=np.float32))

albedo: float = 0.8
light_intensity: float = 1.0

targets: spy.Tensor = module.intensity(albedo, light_intensity, NdotL)

loss_history = []

epsilon = 0.001
learning_rate = 0.95
iteration_count = 10

weights = spy.Tensor.from_numpy(device, np.array([0.1, 0.9], dtype=np.float32))

for _ in range(0, iteration_count):
    weights = weights.with_grads()

    predictions = module.predict(weights, NdotL)
    predictions = predictions.with_grads()

    # Forward pass
    errors = module.squared_error(predictions, targets)
    errors = errors.with_grads()

    loss = np.mean(errors.to_numpy())

    # Backward of the mean reduction
    batch_size = errors.shape[0]
    d_loss_d_errors = np.full(errors.shape, 1.0 / batch_size, dtype=np.float32)
    errors.grad.copy_from_numpy(d_loss_d_errors)

    # Backward of squared_error and intensity
    module.squared_error.bwds(predictions, targets, _result=errors)
    module.predict.bwds(weights, NdotL, _result=predictions)

    # Update weights
    weights = module.update_weight(weights, weights.grad, learning_rate)

    loss_history.append(loss)


predictions: spy.Tensor = module.predict(weights, NdotL)

NdotL_np = NdotL.to_numpy()
predictions_np = predictions.to_numpy()
targets_np = targets.to_numpy()

order = np.argsort(NdotL_np)

fig, (ax_loss, ax_comp) = plt.subplots(1, 2, figsize=(10, 4))

ax_loss.plot(loss_history)
ax_loss.set_title("Loss")
ax_loss.set_xlabel("Iteration")

ax_comp.scatter(NdotL_np, targets_np, s=8, alpha=0.4, label="Targets")
ax_comp.plot(NdotL_np[order], predictions_np[order], color="tab:orange", label="Predictions")
ax_comp.set_title("Intensities")
ax_comp.set_xlabel("Input")
ax_comp.legend()

plt.tight_layout()
plt.show()
