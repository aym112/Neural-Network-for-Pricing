using MathNet.Numerics.Distributions;
using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.GradientAdjustment;
using System;

namespace NeuralNetwork.Layers
{
    internal class DropoutLayer : ILayer
    {
        public int InputSize { get; }
        public int LayerSize { get; }
        
        // The probability of the dropout that we get during deserialization, we store it here and keep it.
        public double KeepProbability { get; }


        // The probability we use to create our Mask_,
        // Since if we kept changing the other probability whe switching from Training and Evaluation Modes, the probability would've been lost.
        public double KeepProbabilityTesting { get; set; }

        public IActivator Activator { get; }

        public IGradientAdjustmentParameters GradientAdjustmentParameters_ { get; }

        public IGradientAdjustment GradientAdjustment_ { get; }
        private int _batchSize;
        public int BatchSize
        {
            get { return _batchSize; }
            set
            {
                _batchSize = value;

                Activation = Matrix<double>.Build.Dense(Weights_.ColumnCount, _batchSize);
                Bias_ = DuplicateBias(Bias_, _batchSize);
            }
        }

        public Matrix<double> Weights_ { get; set; }

        public Matrix<double> Bias_ { get; set; }

        public Matrix<double> Activation { get; set; }

        public Matrix<double> WeightedError { get; set; }

        public Matrix<double> Bj_ { get; set; }

        public Matrix<double> PrevAlpha_ { get; set; }

        // Mask of dropout which cancels neurons following a Bernoulli law of parameter KeepProbabilityTesting.
        public Matrix<double> Mask_ { get; set; }


        public Matrix<double> DuplicateBias(Matrix<double> initialBias, int batchSize)
        {
            Matrix<double> newBias = Matrix<double>.Build.Dense(initialBias.RowCount, batchSize);
            for (int index = 0; index < batchSize; index++)
            {
                newBias.SetColumn(index, initialBias.Column(0));
            }
            return newBias;
        }

        public Matrix<double> OnesMatrix()
        {
            Matrix<double> result = Matrix<double>.Build.Dense(BatchSize, BatchSize);
            for (int i = 0; i < BatchSize; i++)
            {
                for (int j = 0; j < BatchSize; j++)
                {
                    result[i, j] = 1;
                }
            }
            return result;
        }

        public DropoutLayer(double keepProbability, int layerSize, int batchSize)
        {
            LayerSize = layerSize;
            InputSize = layerSize;
            Bias_ = Matrix<double>.Build.Dense(layerSize, 1);
            Weights_ = Matrix<double>.Build.DenseIdentity(layerSize);
            KeepProbability = keepProbability;
            BatchSize = batchSize;
            Activator = new Identity();
            Activation = Matrix<double>.Build.Dense(layerSize, batchSize);
        }

        // Method that creates the Bernoulli (Dropout) Mask using the according batchSize.
        private Matrix<double> GenerateBernoulliMatrix(double probability, int batchSize)
        {
            Matrix<double> matrix = Matrix<double>.Build.Dense(LayerSize, batchSize);

            var bernoulli = new Bernoulli(probability);

            for (int idx = 0; idx < LayerSize; idx++)
            {
                matrix[idx, 0] = bernoulli.Sample() / probability;
            }
            for (int index = 1; index < batchSize; index++)
            {
                matrix.SetColumn(index, matrix.Column(0));
            }

            return matrix;
        }
        // We add the specifications of Dropout to propagate and Backpropagate having Weights being Identity matrix and Bias a zero matrix during initialization.
        public void Propagate(Matrix<double> input)
        {
            PrevAlpha_ = input;
            var Output = Weights_.Transpose() * (input);
            Output += Bias_;
            Output.Map(Activator.Apply, Activation);
            Mask_ = GenerateBernoulliMatrix(KeepProbabilityTesting, BatchSize);
            Activation.PointwiseMultiply(Mask_, Activation);
        }

        public void BackPropagate(Matrix<double> upstreamWeightedErrors)
        {
            Matrix<double> zeta_derivative = Matrix<double>.Build.Dense(LayerSize, BatchSize);
            Activation.Map(Activator.ApplyDerivative, zeta_derivative);
            Bj_ = zeta_derivative.PointwiseMultiply(upstreamWeightedErrors);
            Bj_ = Bj_.PointwiseMultiply(Mask_);
            WeightedError = Weights_ * Bj_;
        }
        public Matrix<double> ComputeGradientWeights()
        {
            return (PrevAlpha_ * Bj_.Transpose()) / BatchSize;
        }
        public Matrix<double> ComputeGradientBias()
        {
            var ones = OnesMatrix();
            return (Bj_ * ones) / BatchSize;
        }

        public void UpdateParameters()
        {
        }

        public bool Equals(ILayer other)
        {
            throw new NotImplementedException();
        }
    }
}