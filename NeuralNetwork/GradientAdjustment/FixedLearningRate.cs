using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuralNetwork.GradientAdjustment
{
    public class FixedLearningRate : IGradientAdjustment
    {
        public double LearningRate_ { get; set; }

        public GradientAdjustmentType Type => GradientAdjustmentType.FixedLearningRate;


        public FixedLearningRate(IGradientAdjustmentParameters gradientAdjustmentParameters)
        {
            LearningRate_ = ((FixedLearningRateParameters)gradientAdjustmentParameters).LearningRate;
        }
        public Matrix<double> UpdateWeights(Matrix<double> gradWeights)
        {
            return LearningRate_ * gradWeights;
        }
        public Matrix<double> UpdateBias(Matrix<double> gradBias, int batchSize)
        {
            return LearningRate_ * gradBias;
        }
    }
}
