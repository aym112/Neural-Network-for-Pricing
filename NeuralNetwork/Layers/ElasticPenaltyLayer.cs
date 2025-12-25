using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.Common.Serialization;
using NeuralNetwork.GradientAdjustment;
using System;

namespace NeuralNetwork.Layers
{
    internal class ElasticPenaltyLayer : ILayer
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

        // Both penalties of the layer, Note that we could have used one as both should be a convex combination in (0,1)
        public double L1PenaltyCoefficient_ { get; set; }

        public double L2PenaltyCoefficient_ { get; set; }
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


        public ElasticPenaltyLayer(StandardLayer underlyingStandardLayer, double l1PenaltyCoefficient, double l2PenaltyCoefficient)
        {
            UnderlyingStandardLayer_ = underlyingStandardLayer;
            L1PenaltyCoefficient_ = l1PenaltyCoefficient;
            L2PenaltyCoefficient_ = l2PenaltyCoefficient;
        }

        public void Propagate(Matrix<double> input)
        {
            UnderlyingStandardLayer_.Propagate(input);
        }

        public void BackPropagate(Matrix<double> upstreamWeightedErrors)
        {
            UnderlyingStandardLayer_.BackPropagate(upstreamWeightedErrors);
        }
        // Same method as in L1PenaltyLayer.
        private Matrix<double> Sign(Matrix<double> input)
        {
            Matrix<double> result = Matrix<double>.Build.Dense(input.RowCount, input.ColumnCount);
            for (int i = 0; i < input.RowCount; i++)
            {
                for (int j = 0; j < input.ColumnCount; j++)
                {
                    if (input[i, j] >= 0) result[i, j] = 1;
                    else result[i, j] = -1;
                }
            }
            return result;
        }
        public void UpdateParameters()
        {
            var tempGradWeights = L1PenaltyCoefficient_ * Sign(Weights_) + L2PenaltyCoefficient_*Weights_ + UnderlyingStandardLayer_.ComputeGradientWeights();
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
