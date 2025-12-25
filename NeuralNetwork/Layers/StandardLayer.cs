using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.GradientAdjustment;
using System;

namespace NeuralNetwork.Layers
{
    internal class StandardLayer : ILayer
    {
        public int InputSize { get; }
        public int LayerSize { get; }
        public IActivator Activator { get; }

        public IGradientAdjustmentParameters GradientAdjustmentParameters_ { get; }
        // New Type we created in order to add new features to the GradientAdjustmentParameters such ad the update of gradient of Weights and Bias in another class.
        public IGradientAdjustment GradientAdjustment_ {  get; }
        // Private field that serves to modify the setter of BatchSize.
        private int _batchSize;
        public int BatchSize {
            get { return _batchSize; }
            set
            {
                _batchSize = value;
                // Whenever the BatchSize is reset, we need to make sure that the Activation Matrix and Bias have coherent dimensions with the new batchSize.
                Activation = Matrix<double>.Build.Dense(Weights_.ColumnCount, _batchSize);
                Bias_ = DuplicateBias(Bias_, _batchSize);
            }
        }
        // Matrix of Weights of the layer.
        public Matrix<double> Weights_ { get; set; }

        // Matrix of Bias of the layer.
        public Matrix<double> Bias_ { get; set; }

        // Matrix of output (Acitvated Output) of a layer.
        public Matrix<double> Activation { get; set; }

        // Matrix of the downStreamError that a layer computes. (Pj in textbook)
        public Matrix<double> WeightedError { get; set; }

        // A Matrix that helps us compute our gradient. (Bj in textbook)
        public Matrix<double> Bj_ {  get; set; }

        // Matrix that helps us keep track of the upstreamInputs when comuting the backpropagation algorithm.
        public Matrix<double> PrevAlpha_ { get; set; }

        // Method that helps us keep the size of the Matrix's that depend on BatchSize have coherent dimensions when changing batchSize.
        public Matrix<double> DuplicateBias(Matrix<double> initialBias, int batchSize)
        {
            Matrix<double> newBias = Matrix<double>.Build.Dense(initialBias.RowCount, batchSize);
            for (int index=0; index< batchSize; index++)
            {
                newBias.SetColumn(index, initialBias.Column(0));
            }
            return newBias;
        }
        // Matrix of Ones to compute the Gradient of bias in different batchSizes.
        public Matrix<double> OnesMatrix()
        {
            Matrix<double> result = Matrix<double>.Build.Dense(_batchSize, _batchSize);
            for (int i=0; i<_batchSize; i++)
            {
                for (int j=0; j<_batchSize; j++)
                {
                    result[i, j] = 1;
                }
            }
            return result;
        }

        public StandardLayer(Matrix<double> initialWeights, Matrix<double> initialBias, int batchSize, IActivator activator, IGradientAdjustmentParameters GradientAdjustmentParameters, IGradientAdjustment gradientAdjustment)
        {
            LayerSize = initialWeights.ColumnCount;
            InputSize = initialWeights.RowCount;
            Weights_ = initialWeights;
            Activator = activator ?? throw new ArgumentNullException(nameof(activator));
            Activation = Matrix<double>.Build.Dense(initialWeights.ColumnCount, batchSize);
            Bias_ = DuplicateBias(initialBias, batchSize);
            BatchSize = batchSize;
            GradientAdjustmentParameters_ = GradientAdjustmentParameters;
            GradientAdjustment_ = gradientAdjustment;
        }

        public void Propagate(Matrix<double> input)
        {
            PrevAlpha_ = input;
            var Output = Weights_.Transpose() * (input);
            Output += Bias_;
            Output.Map(Activator.Apply, Activation);
        }

        public void BackPropagate(Matrix<double> upstreamWeightedErrors)
        {
            Matrix<double> zeta_derivative = Matrix<double>.Build.Dense(LayerSize, _batchSize);
            Activation.Map(Activator.ApplyDerivative, zeta_derivative);
            Bj_ = zeta_derivative.PointwiseMultiply(upstreamWeightedErrors);
            WeightedError = Weights_ * Bj_;
        }
        // Computing the Gradient of Weights.
        public Matrix<double> ComputeGradientWeights()
        {
            return (PrevAlpha_ * Bj_.Transpose()) / BatchSize;
        }
        // Computing the Gradient of Bias.
        public Matrix<double> ComputeGradientBias()
        {
            var ones = OnesMatrix();
            return (Bj_ * ones) / BatchSize;
        }

        public void UpdateParameters()
        {
            var tempGradWeights = ComputeGradientWeights();
            var tempGradBias = ComputeGradientBias();
            Weights_ -= GradientAdjustment_.UpdateWeights(tempGradWeights);
            Bias_ -= GradientAdjustment_.UpdateBias(tempGradBias, BatchSize);
        }

        public bool Equals(ILayer other)
        {
            throw new NotImplementedException();
        }
    }
}
