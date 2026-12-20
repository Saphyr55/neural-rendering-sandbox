
[Differentiable]
float intensity(float albedo, float light_intensity, no_diff float ndotl)
{
    return albedo * light_intensity * ndotl;
}

[Differentiable]
float predict(float2 weights, no_diff float input)
{
    return intensity(weights.x, weights.y, input);
}

[Differentiable]
float squared_error(float prediction, no_diff float target)
{
    float difference = prediction - target;
    return difference * difference;
}

float update_weight(float weight, float gradient, float learning_rate)
{
    return weight - learning_rate * gradient;
}
