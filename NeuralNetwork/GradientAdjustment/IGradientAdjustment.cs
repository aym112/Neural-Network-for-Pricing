using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using System;
using System.Collections.Generic;
using System.Text;


namespace NeuralNetwork.GradientAdjustment
{/// <summary>
 /// Interface for classes that modify the Gradient of according to the chosen optimization Algrorithm.
 /// </summary>
    public interface IGradientAdjustment
    {
        /// <summary>
        /// Applies the needed operations that concern the according GradientType to the gradient of the Weights.
        /// </summary>
        /// <value>
        /// The gradient of Weights precomputed by the layer itself.
        /// </value>
        public Matrix<double> UpdateWeights(Matrix<double> gradWeights);

        /// <summary>
        /// Applies the needed operations that concern the according GradientType to the gradient of the Bias of the layer.
        /// </summary>
        /// <value>
        /// The gradient of Bias precomputed by the layer itself.
        /// </value>
        public Matrix<double> UpdateBias(Matrix<double> gradBias, int batchSize);
        GradientAdjustmentType Type { get; }

    }
}
