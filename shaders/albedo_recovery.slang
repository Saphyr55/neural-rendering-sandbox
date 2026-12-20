
[Differentiable]
float intensity(float albedo, float light_intensity, no_diff float ndotl)
{
    return albedo * light_intensity * ndotl;
}

[Differentiable]
float squared_error(float2 weights, no_diff float input, no_diff float reference)
{
    float w0 = weights[0];
    float w1 = weights[1];

    float result = intensity(w0, w1, input);

    float error = result - reference;

    return error * error;
}

float2 derived_squared_error(float2 weights, float input, float reference)
{
    float w0 = weights[0];
    float w1 = weights[1];

    float error = w0 * w1 * input - reference;
    float error_w0 = 2 * w1 * input * error;
    float error_w1 = 2 * w0 * input * error;

    return float2(error_w0, error_w1);
}

float2x2 dif_squared_error(float2 weights, float input, float reference, float epsilon)
{
    float w0 = weights[0];
    float w1 = weights[1];

    float loss_plus_w0 = squared_error(float2(w0 + epsilon, w1), input, reference);
    float loss_minus_w0 = squared_error(float2(w0 - epsilon, w1), input, reference);

    float loss_plus_w1 = squared_error(float2(w0, w1 + epsilon), input, reference);
    float loss_minus_w1 = squared_error(float2(w0, w1 - epsilon), input, reference);

    return float2x2(
        loss_plus_w0, loss_minus_w0,
        loss_plus_w1, loss_minus_w1);
}

float update_weight(float w, float gradient, float learning_rate)
{
    return w - learning_rate * gradient;
}
