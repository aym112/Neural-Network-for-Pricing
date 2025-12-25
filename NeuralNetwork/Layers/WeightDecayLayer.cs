using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.Common.Serialization;
using NeuralNetwork.GradientAdjustment;
using System;

namespace NeuralNetwork.Layers
{
    internal class WeightDecayLayer : ILayer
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
        // Field of the decay rate for this Regularization method.
        public double DecayRate_ { get; set; }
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


        public WeightDecayLayer(StandardLayer underlyingStandardLayer, double decayRate)
        {
            UnderlyingStandardLayer_ = underlyingStandardLayer;
            DecayRate_ = decayRate;
        }

        public void Propagate(Matrix<double> input)
        {
            UnderlyingStandardLayer_.Propagate(input);
        }

        public void BackPropagate(Matrix<double> upstreamWeightedErrors)
        {
            UnderlyingStandardLayer_.BackPropagate(upstreamWeightedErrors);
        }
        // Now we compute the regularization.
        public void UpdateParameters()
        {
            var tempGradWeights = UnderlyingStandardLayer_.ComputeGradientWeights();
            var tempGradBias = UnderlyingStandardLayer_.ComputeGradientBias();
            Weights_ = (1-DecayRate_)*Weights_ - GradientAdjustment_.UpdateWeights(tempGradWeights);
            Bias_ = (1 - DecayRate_)*Bias_ - GradientAdjustment_.UpdateBias(tempGradBias, BatchSize);
        }

        public bool Equals(ILayer other)
        {
            throw new NotImplementedException();
        }
    }
}
