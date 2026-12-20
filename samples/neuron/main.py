import matplotlib.pyplot as plt
import numpy as np
import slangpy as spy

import settings as settings

rng = np.random.default_rng(settings.SEED)

# Create a SlangPy device; it will look in the local folder for any Slang includes
device = spy.create_device(
    include_paths=[settings.SHADERS_PATH.absolute()],
)

# Load the albedo_recovery module
module = spy.Module.load_from_file(
    device=device,
    path="neuron/neuron.slang",
)

# Create the data
TARGETS_SIZE: int = 1024

cosThetaL = spy.Tensor.from_numpy(device, rng.random(size=(TARGETS_SIZE,), dtype=np.float32))

diffuse: float = 0.7
ambiant: float = 0.15

targets: spy.Tensor = module.shading(diffuse, ambiant, cosThetaL)

loss_history = []

learning_rate: float = 0.3
iteration_count: int = 300

initial_weight: float = 0.2
initial_bias: float = 0.5
parameters = spy.Tensor.from_numpy(
    device, np.array([initial_weight, initial_bias], dtype=np.float32)
)

for iteration in range(0, iteration_count):
    parameters = parameters.with_grads()

    predictions = module.neuron(parameters, cosThetaL)
    predictions = predictions.with_grads()

    # Forward pass
    errors = module.squared_error(predictions, targets)
    errors = errors.with_grads()

    loss = np.mean(errors.to_numpy())
    loss_history.append(loss)

    # Backward of the mean reduction
    batch_size = errors.shape[0]
    d_loss_d_errors = np.full(errors.shape, 1.0 / batch_size, dtype=np.float32)
    errors.grad.copy_from_numpy(d_loss_d_errors)

    # Backward
    module.squared_error.bwds(predictions, targets, _result=errors)
    module.neuron.bwds(parameters, cosThetaL, _result=predictions)

    if iteration % 10 == 0:
        print(f"Iteration: {iteration}")
        print(f"\tLoss: {loss:.8f}")
        print(f"\tParameters: {parameters.to_numpy()}")
        print(f"\tGradients: {parameters.grad.to_numpy()}")

    # Update parameters
    parameters = module.update_weight(parameters, parameters.grad, learning_rate)

predictions: spy.Tensor = module.neuron(parameters, cosThetaL)

NdotL_np = cosThetaL.to_numpy()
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
