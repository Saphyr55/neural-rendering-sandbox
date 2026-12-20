
float intensity(float albedo, float ndotl)
{
    return albedo * ndotl;
}

float squared_error(float weight, float model, float reference)
{
    float error = weight * model - reference;
    return error * error;
}

float3 dif_squared_error(float weight, float model, float reference, float espilon)
{
    float loss = squared_error(weight, model, reference);
    float left = squared_error(weight + espilon, model, reference);
    float right = squared_error(weight - espilon, model, reference);
    return float3(loss, left, right);
}
