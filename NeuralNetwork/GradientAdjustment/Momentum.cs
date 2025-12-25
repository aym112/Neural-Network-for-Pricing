using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuralNetwork.GradientAdjustment
{
    public class Momentum : IGradientAdjustment
    {
        public Matrix<double> VWeights_ { get; set; }
        public Matrix<double> VBias_ { get; set; }
        public double LearningRate_ { get; set; }
        public double Momentum_ { get; set; }
        public GradientAdjustmentType Type => GradientAdjustmentType.Momentum;
        public Momentum(IGradientAdjustmentParameters gradientAdjustmentParameters, int weightsRows, int weightsCols, int biasRows)
        {
            LearningRate_ = ((MomentumParameters)gradientAdjustmentParameters).LearningRate;
            Momentum_ = ((MomentumParameters)gradientAdjustmentParameters).Momentum;
            // Initialize the velocity matrices with zeros based on the provided sizes
            VWeights_ = Matrix<double>.Build.Dense(weightsRows, weightsCols);
            VBias_ = Matrix<double>.Build.Dense(biasRows, 1);
        }
        public Matrix<double> UpdateWeights(Matrix<double> gradWeights)
        {
            VWeights_ = Momentum_ * VWeights_ + (1-Momentum_) * gradWeights;
            return LearningRate_ * VWeights_;
        }
        private Matrix<double> DuplicateBias(Matrix<double> vBias, int batchSize)
        {
            Matrix<double> newBias = Matrix<double>.Build.Dense(vBias.RowCount, batchSize);
            for (int index = 0; index < batchSize; index++)
            {
                newBias.SetColumn(index, vBias.Column(0));
            }
            return newBias;
        }
        public Matrix<double> UpdateBias(Matrix<double> gradBias, int batchSize)
        {
            VBias_ = DuplicateBias(VBias_, batchSize);
            VBias_ = Momentum_ * VBias_ + (1 - Momentum_) * gradBias;
            return LearningRate_ * VBias_;
        }
    }
}
