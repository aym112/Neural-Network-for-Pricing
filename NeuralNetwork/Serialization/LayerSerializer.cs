using NeuralNetwork.Common.Layers;
using NeuralNetwork.Common.Serialization;
using NeuralNetwork.Layers;
using System;

namespace NeuralNetwork.Serialization
{
    internal class LayerSerializer : ILayerSerializer
    {

        public ISerializedLayer Serialize(ILayer layer)
        {
            switch (layer)
            {
                case StandardLayer standardLayer:
                    return SerializeStandardLayer(standardLayer);
                case L1PenaltyLayer serializedL1PenaltyLayer:
                    return SerializeL1PenaltyLayer(serializedL1PenaltyLayer);
                case L2PenaltyLayer serializedL2PenaltyLayer:
                    return SerializeL2PenaltyLayer(serializedL2PenaltyLayer);
                case ElasticPenaltyLayer serializedElasticPenaltyLayer:
                    return SerializeElasticPenaltyLayer(serializedElasticPenaltyLayer);
                case WeightDecayLayer serializedWeightDecayLayer:
                    return SerializeWeightDecayLayer(serializedWeightDecayLayer);
                case InputStandardizingLayer serializedInputStandardizingLayer:
                    return SerializeInputStandardizingLayer(serializedInputStandardizingLayer);
                case DropoutLayer serializedDropoutLayer:
                    return SerializeDropoutLayer(serializedDropoutLayer);
                default:
                    throw new InvalidOperationException("Unknown layer type: " + layer.GetType());
            }
        }
        // We call this method when serializing the other layers that have underlyingLayers as the underlying layer is chosen to always be a StandardLayer
        private ISerializedLayer SerializeStandardLayer(StandardLayer standardLayer)
        {
            var serializedLayer = new SerializedStandardLayer(standardLayer.Bias_.Column(0).ToArray(), standardLayer.Weights_.Transpose().ToColumnArrays(), standardLayer.Activator.Type, standardLayer.GradientAdjustmentParameters_);
            return serializedLayer;
        }
        private ISerializedLayer SerializeL1PenaltyLayer(L1PenaltyLayer l1PenaltyLayer)
        {
            var serializedStandard = SerializeStandardLayer(l1PenaltyLayer.UnderlyingStandardLayer_);
            var serializedLayer = new SerializedL1PenaltyLayer(serializedStandard, l1PenaltyLayer.PenaltyCoefficient_);
            return serializedLayer;
        }
        private ISerializedLayer SerializeL2PenaltyLayer(L2PenaltyLayer l2PenaltyLayer)
        {
            var serializedStandard = SerializeStandardLayer(l2PenaltyLayer.UnderlyingStandardLayer_);
            var serializedLayer = new SerializedL2PenaltyLayer(serializedStandard, l2PenaltyLayer.PenaltyCoefficient_);
            return serializedLayer;
        }
        private ISerializedLayer SerializeElasticPenaltyLayer(ElasticPenaltyLayer elasticPenaltyLayer)
        {
            var serializedStandard = SerializeStandardLayer(elasticPenaltyLayer.UnderlyingStandardLayer_);
            var serializedLayer = new SerializedElasticPenaltyLayer(serializedStandard, elasticPenaltyLayer.L1PenaltyCoefficient_, elasticPenaltyLayer.L2PenaltyCoefficient_);
            return serializedLayer;
        }
        private ISerializedLayer SerializeWeightDecayLayer(WeightDecayLayer weightDecayLayer)
        {
            var serializedStandard = SerializeStandardLayer(weightDecayLayer.UnderlyingStandardLayer_);
            var serializedLayer = new SerializedWeightDecayLayer(serializedStandard, weightDecayLayer.DecayRate_);
            return serializedLayer;
        }
        private ISerializedLayer SerializeInputStandardizingLayer(InputStandardizingLayer inputStandardizingLayer)
        {
            var serializedStandard = SerializeStandardLayer(inputStandardizingLayer.UnderlyingStandardLayer_);
            var serializedLayer = new SerializedInputStandardizingLayer(serializedStandard, inputStandardizingLayer.Mean_, inputStandardizingLayer.StdDev_);
            return serializedLayer;
        }
        private ISerializedLayer SerializeDropoutLayer(DropoutLayer dropoutLayer)
        {
            var serializedLayer = new SerializedDropoutLayer(dropoutLayer.LayerSize, dropoutLayer.KeepProbability);
            return serializedLayer;
        }
    }
}