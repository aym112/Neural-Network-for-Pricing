using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuralNetwork.GradientAdjustment
{
    public class Adam : IGradientAdjustment
    {
        public double StepSize { get; set; }
        public double FirstMomentDecay { get; set; }
        public double SecondMomentDecay { get; set; }
        public double DenominatorFactor { get; set; }
        public Matrix<double> SWeights_ { get; set; }
        public Matrix<double> SBias_ { get; set; }
        public Matrix<double> VWeights_ { get; set; }
        public Matrix<double> VBias_ { get; set; }
        // Parameter to track the epoch we're at.
        public int IterationNumber { get; set; }
        public GradientAdjustmentType Type => GradientAdjustmentType.Adam;
        public Adam(IGradientAdjustmentParameters gradientAdjustmentParameters, int weightsRows, int weightsCols, int biasRows)
        {
            StepSize = ((AdamParameters)gradientAdjustmentParameters).StepSize;
            FirstMomentDecay = ((AdamParameters)gradientAdjustmentParameters).FirstMomentDecay;
            SecondMomentDecay = ((AdamParameters)gradientAdjustmentParameters).SecondMomentDecay;
            DenominatorFactor = ((AdamParameters)gradientAdjustmentParameters).DenominatorFactor;
            VWeights_ = Matrix<double>.Build.Dense(weightsRows, weightsCols);
            VBias_ = Matrix<double>.Build.Dense(biasRows, 1);
            SWeights_ = Matrix<double>.Build.Dense(weightsRows, weightsCols);
            SBias_ = Matrix<double>.Build.Dense(biasRows, 1);
            IterationNumber = 0;
        }
        public Matrix<double> UpdateWeights(Matrix<double> gradWeights)
        {
            IterationNumber++;
            Matrix<double> g = gradWeights.PointwiseMultiply(gradWeights);
            VWeights_ = FirstMomentDecay * VWeights_ + (1 - FirstMomentDecay) * gradWeights;
            SWeights_ = SecondMomentDecay * SWeights_ + (1 - SecondMomentDecay) * g;
            Matrix<double> vWeightsCorr = VWeights_ / (1 - Math.Pow(FirstMomentDecay, IterationNumber));
            Matrix<double> sWeightsCorr = SWeights_ / (1 - Math.Pow(SecondMomentDecay, IterationNumber));
            var ones = OnesMatrix(gradWeights.RowCount, gradWeights.ColumnCount);
            var sqrt = sWeightsCorr.PointwiseSqrt();
            var denom = sqrt + DenominatorFactor*ones;
            Matrix<double> resWeights = vWeightsCorr.PointwiseDivide(denom);
            return StepSize * resWeights;
        }
        // return a Matrix of ones to help during the addition of sqrt(r')+delta*ones.
        private Matrix<double> OnesMatrix(int nbRows, int nbCols)
        {
            Matrix<double> result = Matrix<double>.Build.Dense(nbRows, nbCols);
            for (int i = 0; i < nbRows; i++)
            {
                for (int j = 0; j < nbCols; j++)
                {
                    result[i, j] = 1;
                }
            }
            return result;
        }
        // Returns a duplicated version of the first column of the Matrix given in parameter to take into consideration the new BatchSize.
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
            SBias_ = DuplicateBias(SBias_, batchSize);
            Matrix<double> g = gradBias.PointwiseMultiply(gradBias);
            VBias_ = FirstMomentDecay * VBias_ + (1 - FirstMomentDecay) * gradBias;
            SBias_ = SecondMomentDecay * SBias_ + (1 - SecondMomentDecay) * g;
            Matrix<double> vBiasCorr = VBias_ / (1 - Math.Pow(FirstMomentDecay, IterationNumber));
            Matrix<double> sBiasCorr = SBias_ / (1 - Math.Pow(SecondMomentDecay, IterationNumber));
            var ones = OnesMatrix(gradBias.RowCount, batchSize);
            var sqrt = sBiasCorr.PointwiseSqrt();
            var denom = sqrt + DenominatorFactor * ones;
            Matrix<double> resBias = vBiasCorr.PointwiseDivide(denom);
            return StepSize * resBias;
        }
    }
}
        