using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.Common.Serialization;
using NeuralNetwork.GradientAdjustment;
using System;

namespace NeuralNetwork.Layers
{
    internal class L1PenaltyLayer : ILayer
    {
        // In the following, we know that classes that have UnderlyingLayers (that we suppose are Standard) all inherit their fields from the said layer.
        // Hence we connect the fields of this layer directly to those of its underlyingLayer.
        public int InputSize
        {
            get { return UnderlyingStandardLayer_.InputSize; }
        }
        public int LayerSize
        {
            get { return UnderlyingStandardLayer_.LayerSize; }
        }
        public IActivator Activator
        {
            get { return UnderlyingStandardLayer_.Activator; }
        }
        public IGradientAdjustment GradientAdjustment_
        {
            get { return UnderlyingStandardLayer_.GradientAdjustment_; }
        }

        public StandardLayer UnderlyingStandardLayer_ { get; set; }
        // Field of the Penalty Coefficient for this Regularization method.
        public double PenaltyCoefficient_ { get; set; }
        public IGradientAdjustmentParameters GradientAdjustmentParameters_
        {
            get { return UnderlyingStandardLayer_.GradientAdjustmentParameters_; }
        }
        public int BatchSize
        {
            get { return UnderlyingStandardLayer_.BatchSize; }
            set
            {
                UnderlyingStandardLayer_.BatchSize = value;
            }
        }
        public Matrix<double> Weights_
        {
            get { return UnderlyingStandardLayer_.Weights_; }
            set
            {
                UnderlyingStandardLayer_.Weights_ = value;
            }
        }

        public Matrix<double> Bias_
        {
            get { return UnderlyingStandardLayer_.Bias_; }
            set
            {
                UnderlyingStandardLayer_.Bias_ = value;
            }
        }

        public Matrix<double> Activation
        {
            get { return UnderlyingStandardLayer_.Activation; }
            set
            {
                UnderlyingStandardLayer_.Activation = value;
            }
        }

        public Matrix<double> WeightedError
        {
            get { return UnderlyingStandardLayer_.WeightedError; }
            set
            {
                UnderlyingStandardLayer_.WeightedError = value;
            }
        }

        public Matrix<double> Bj_
        {
            get { return UnderlyingStandardLayer_.Bj_; }
            set
            {
                UnderlyingStandardLayer_.Bj_ = value;
            }
        }

        public Matrix<double> PrevAlpha_
        {
            get { return UnderlyingStandardLayer_.PrevAlpha_; }
            set
            {
                UnderlyingStandardLayer_.PrevAlpha_ = value;
            }
        }


        public L1PenaltyLayer(StandardLayer underlyingStandardLayer, double penaltyCoefficient)
        {
            UnderlyingStandardLayer_ = underlyingStandardLayer;
            PenaltyCoefficient_ = penaltyCoefficient;
        }

        public void Propagate(Matrix<double> input)
        {
            UnderlyingStandardLayer_.Propagate(input);
        }

        public void BackPropagate(Matrix<double> upstreamWeightedErrors)
        {
            UnderlyingStandardLayer_.BackPropagate(upstreamWeightedErrors);
        }


        // Method to help compute the sign of a Matrix.
        private Matrix<double> Sign(Matrix<double> input) {
            Matrix<double> result = Matrix<double>.Build.Dense(input.RowCount, input.ColumnCount);
            for (int i = 0; i < input.RowCount; i++)
            {
                for (int j = 0; j < input.ColumnCount; j++)
                {
                    if(input[i, j]>=0) result[i, j] = 1;
                    else result[i, j] = -1;
                }
            }
            return result;
        }
        public void UpdateParameters()
        {
            var tempGradWeights = PenaltyCoefficient_ * Sign(Weights_) + UnderlyingStandardLayer_.ComputeGradientWeights();
            //No reason to regularise the bias
            var tempGradBias = UnderlyingStandardLayer_.ComputeGradientBias();
            Weights_ -= GradientAdjustment_.UpdateWeights(tempGradWeights);
            Bias_ -= GradientAdjustment_.UpdateBias(tempGradBias, BatchSize);
        }

        public bool Equals(ILayer other)
        {
            throw new NotImplementedException();
        }
    }
}
