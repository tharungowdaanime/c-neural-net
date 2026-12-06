#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"
#include "nn.h"

int main(void) {
   
    srand(42);

    const int batch_size = 4;
    const int in_dim = 2;
    const int hidden_dim = 4;
    const int out_dim = 1;

    /* XOR dataset: X (4x2) and Y (4x1) */
    Matrix x = mat_alloc(batch_size, in_dim);
    Matrix y = mat_alloc(batch_size, out_dim);

    mat_set(&x, 0, 0, 0.0); mat_set(&x, 0, 1, 0.0); mat_set(&y, 0, 0, 0.0);
    mat_set(&x, 1, 0, 0.0); mat_set(&x, 1, 1, 1.0); mat_set(&y, 1, 0, 1.0);
    mat_set(&x, 2, 0, 1.0); mat_set(&x, 2, 1, 0.0); mat_set(&y, 2, 0, 1.0);
    mat_set(&x, 3, 0, 1.0); mat_set(&x, 3, 1, 1.0); mat_set(&y, 3, 0, 0.0);

    Network net = net_alloc(in_dim, hidden_dim, out_dim, batch_size);

    const int epochs = 10000;
    const double lr = 1.0;

    for (int epoch = 0; epoch <= epochs; epoch++) {
        net_forward(&net, &x);
        double loss = mse_loss(&net.a2, &y);

        if (epoch % 1000 == 0) {
            printf("Epoch %5d | MSE Loss: %.6f\n", epoch, loss);
        }

        net_backward(&x, &net, &y);
        net_step(&net, lr);
    }

   
    net_forward(&net, &x);
    printf("\nPredicted outputs a2 (4x1):\n");
    mat_print(&net.a2);

    printf("\nTarget outputs y (4x1):\n");
    mat_print(&y);

    mat_free(&x);
    mat_free(&y);
    net_free(&net);
    return 0;
}