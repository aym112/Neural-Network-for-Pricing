using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.GradientAdjustmentParameters;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuralNetwork.GradientAdjustment
{
    public class GradientFactory {
        public IGradientAdjustment getGradientAdjustment(IGradientAdjustmentParameters GradientAdjustmentParameters, int weightsRows, int weightsCols, int biasesSize)
        {
            switch (GradientAdjustmentParameters.Type)
            {
                case GradientAdjustmentType.Momentum:
                    return new Momentum(GradientAdjustmentParameters, weightsRows, weightsCols, biasesSize);

                case GradientAdjustmentType.FixedLearningRate:
                    return new FixedLearningRate(GradientAdjustmentParameters);
                case GradientAdjustmentType.Adam:
                    return new Adam(GradientAdjustmentParameters, weightsRows, weightsCols, biasesSize);
                case GradientAdjustmentType.Nesterov:
                    return new Nesterov(GradientAdjustmentParameters, weightsRows, weightsCols, biasesSize);
                default:
                    throw new InvalidOperationException("Unknown gradient type: " + GradientAdjustmentParameters.Type.ToString());
            }
        }
    }
}

