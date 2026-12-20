
float shading(float diffuse, float ambient, float cosThetaL)
{
    return diffuse * max(0.0f, cosThetaL) + ambient;
}

float specular(float cosThetaH, int shininess)
{
    return pow(max(0.0f, cosThetaH), shininess);
}

[Differentiable]
float ReLU(float x)
{
    return max(0.0f, x);
}

[Differentiable]
float neuron(float2 parameters, no_diff float input)
{
    float weight = parameters.x;
    float bias = parameters.y;

    float output = weight * input + bias;

    return ReLU(output);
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
