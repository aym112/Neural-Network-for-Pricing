using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.Common.Serialization;
using NeuralNetwork.GradientAdjustment;
using System;
using System.Reflection;

namespace NeuralNetwork.Layers
{
    internal class InputStandardizingLayer : ILayer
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

        // Fields of the empirical mean and Standard Deviation of the input Training Data.
        public double[] Mean_ { get; set; }
        public double[] StdDev_ { get; set; }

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

        public InputStandardizingLayer(StandardLayer underlyingStandardLayer, double[] mean, double[] stdDev)
        {
            UnderlyingStandardLayer_ = underlyingStandardLayer;
            Mean_ = mean;
            StdDev_ = stdDev;
        }

        // Before propagating, we standardize the inputs.
        public void Propagate(Matrix<double> input)
        {
            var meanMat = UnderlyingStandardLayer_.DuplicateBias(Matrix<double>.Build.DenseOfColumnArrays(Mean_), BatchSize);
            var stdDevMat = UnderlyingStandardLayer_.DuplicateBias(Matrix<double>.Build.DenseOfColumnArrays(StdDev_), BatchSize);
            var standarizedInput = (input - meanMat).PointwiseDivide(stdDevMat);
            UnderlyingStandardLayer_.Propagate(standarizedInput);
        }

        public void BackPropagate(Matrix<double> upstreamWeightedErrors)
        {
            UnderlyingStandardLayer_.BackPropagate(upstreamWeightedErrors);
        }

        public void UpdateParameters()
        {
            UnderlyingStandardLayer_.UpdateParameters();
        }

        public bool Equals(ILayer other)
        {
            throw new NotImplementedException();
        }
    }
}

