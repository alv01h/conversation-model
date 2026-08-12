def forward(x1, x2):
    h1 = x1 * 0.5 + x2 * 0.2 + 0.3
    h2 = x1 * 0.6 + x2 * (-0.6) + 0.25

    o1 = h1 * 0.8 + h2 * 0.4 - 0.5

    return o1


print(forward(1.5, 0.5))
print(forward(0, 1))