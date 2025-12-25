using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common.Activators;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.Common.Serialization;
using NeuralNetwork.GradientAdjustment;
using NeuralNetwork.Layers;
using System;

namespace NeuralNetwork.Serialization
{
    internal static class LayerDeserializer
    {
        public static ILayer Deserialize(ISerializedLayer serializedLayer, int batchSize)
        {
            switch (serializedLayer.Type)
            {
                case LayerType.Standard:
                    var standardSerialized = serializedLayer as SerializedStandardLayer;
                    return DeserializeStandardLayer(standardSerialized, batchSize);
                case LayerType.L1Penalty:
                    var l1PenaltySerialized = serializedLayer as SerializedL1PenaltyLayer;
                    return DeserializeL1PenaltyLayer(l1PenaltySerialized, batchSize);
                case LayerType.L2Penalty:
                    var l2PenaltySerialized = serializedLayer as SerializedL2PenaltyLayer;
                    return DeserializeL2PenaltyLayer(l2PenaltySerialized, batchSize);
                case LayerType.ElasticPenalty:
                    var elasticPenaltySerialized = serializedLayer as SerializedElasticPenaltyLayer;
                    return DeserializElasticPenaltyLayer(elasticPenaltySerialized, batchSize);
                case LayerType.WeightDecay:
                    var weightDecaySerialized = serializedLayer as SerializedWeightDecayLayer;
                    return DeserializeWeightDecayLayer(weightDecaySerialized, batchSize);
                case LayerType.InputStandardizing:
                    var inputStandardizingSerialized = serializedLayer as SerializedInputStandardizingLayer;
                    return DeserializeInputStandardizingLayer(inputStandardizingSerialized, batchSize);
                case LayerType.Dropout:
                    var dropoutSerialized = serializedLayer as SerializedDropoutLayer;
                    return DeserializeDropoutLayer(dropoutSerialized, batchSize);
                default:
                    throw new InvalidOperationException("Unknown layer type to deserialize");
            }
        }
        // We call this method when deserializing the other layers that have underlyingLayers as the underlying layer is chosen to always be a StandardLayer.
        private static ILayer DeserializeStandardLayer(SerializedStandardLayer standardSerialized, int batchSize)
        {

            var weights = Matrix<double>.Build.DenseOfRowArrays(standardSerialized.Weights);
            var bias = Matrix<double>.Build.DenseOfColumnArrays(standardSerialized.Bias);
            var activator = ActivatorFactory.Build(standardSerialized.ActivatorType);
            var gradFactory = new GradientFactory();
            var gradientAdjustment = gradFactory.getGradientAdjustment(standardSerialized.GradientAdjustmentParameters, weights.RowCount, weights.ColumnCount, bias.RowCount);
            var gradientParameters = standardSerialized.GradientAdjustmentParameters;
            return  new StandardLayer(weights, bias, batchSize, activator, gradientParameters, gradientAdjustment);

        }

        private static ILayer DeserializeL1PenaltyLayer(SerializedL1PenaltyLayer l1PenaltySerialized, int batchSize)
        {
            var standardSerialized = l1PenaltySerialized.UnderlyingSerializedLayer as SerializedStandardLayer;
            var layer = DeserializeStandardLayer(standardSerialized, batchSize) as StandardLayer;
            return new L1PenaltyLayer(layer, l1PenaltySerialized.PenaltyCoefficient);

        }

        private static ILayer DeserializeL2PenaltyLayer(SerializedL2PenaltyLayer l2PenaltySerialized, int batchSize)
        {
            var standardSerialized = l2PenaltySerialized.UnderlyingSerializedLayer as SerializedStandardLayer;
            var layer = DeserializeStandardLayer( standardSerialized, batchSize) as StandardLayer;
            return new L2PenaltyLayer(layer, l2PenaltySerialized.PenaltyCoefficient);

        }

        private static ILayer DeserializElasticPenaltyLayer(SerializedElasticPenaltyLayer elasticPenaltySerialized, int batchSize)
        {
            var standardSerialized = elasticPenaltySerialized.UnderlyingSerializedLayer as SerializedStandardLayer;
            var layer = DeserializeStandardLayer(standardSerialized, batchSize) as StandardLayer;
            return new ElasticPenaltyLayer(layer, elasticPenaltySerialized.L1PenaltyCoefficient, elasticPenaltySerialized.L2PenaltyCoefficient);

        }

        private static ILayer DeserializeWeightDecayLayer(SerializedWeightDecayLayer weightDecaySerialized, int batchSize)
        {
            var standardSerialized = weightDecaySerialized.UnderlyingSerializedLayer as SerializedStandardLayer;
            var layer = DeserializeStandardLayer(standardSerialized, batchSize) as StandardLayer;
            return new WeightDecayLayer(layer, weightDecaySerialized.DecayRate);

        }
        private static ILayer DeserializeInputStandardizingLayer(SerializedInputStandardizingLayer inputStandardizingSerialized, int batchSize)
        {
            var standardSerialized = inputStandardizingSerialized.UnderlyingSerializedLayer as SerializedStandardLayer;
            var layer = DeserializeStandardLayer(standardSerialized, batchSize) as StandardLayer;
            return new InputStandardizingLayer(layer, inputStandardizingSerialized.Mean, inputStandardizingSerialized.StdDev);
        }
        private static ILayer DeserializeDropoutLayer(SerializedDropoutLayer dropoutSerialized, int batchSize)
        {
            return new DropoutLayer(dropoutSerialized.KeepProbability, dropoutSerialized.LayerSize, batchSize);
        }
    }
}