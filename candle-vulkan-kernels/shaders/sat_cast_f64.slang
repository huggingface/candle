// Saturating f64 -> integer conversions matching Rust's integer `as` cast
// semantics. Kept separate from `sat_cast.slang` so non-f64 cast shaders do
// not require the `shaderFloat64` device feature.
module sat_cast_f64;

public int32_t sat_f64_i32(double x)
{
    if (isnan(x)) { return 0; }
    return int32_t(clamp(x, -2147483648.0lf, 2147483647.0lf));
}
public uint32_t sat_f64_u32(double x)
{
    if (isnan(x)) { return 0u; }
    return uint32_t(clamp(x, 0.0lf, 4294967295.0lf));
}
public int64_t sat_f64_i64(double x)
{
    if (isnan(x)) { return 0; }
    return int64_t(clamp(x, -9223372036854775808.0lf, 9223372036854773760.0lf));
}
public int16_t sat_f64_i16(double x)
{
    if (isnan(x)) { return (int16_t)0; }
    return int16_t(clamp(x, -32768.0lf, 32767.0lf));
}
public uint8_t sat_f64_u8(double x)
{
    if (isnan(x)) { return (uint8_t)0; }
    return uint8_t(clamp(x, 0.0lf, 255.0lf));
}
