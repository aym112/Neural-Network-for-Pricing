using MathNet.Numerics.LinearAlgebra;
using NeuralNetwork.Common;
using NeuralNetwork.Common.Layers;
using NeuralNetwork.Layers;
using System;

namespace NeuralNetwork
{
    public sealed class Network : INetwork
    {
        
        public ILayer[] Layers { get; }
        public int LayerNb { get; }
        internal ILayer OutputLayer => Layers[LayerNb - 1];
        public Matrix<double> Output => OutputLayer.Activation;
        private Mode Mode_;
        // We go through the layers and modify the probability of the Dropout layers whenever the network Mode is modified so as to only dropout neurons during training
        // And never during Evaluation Mode.
        public Mode Mode { get { return Mode_; }
            set {
                Mode_ = value;
                for (int i = 0; i < LayerNb; i++)
                {
                    // It would've been better to nit use the is condition, but we didn't want (and weren't able) to have a layer know its Mode by putting a Mode field in them.
                    if (Layers[i] is DropoutLayer layer)
                    {
                        layer.KeepProbabilityTesting = (Mode_ == Mode.Evaluation) ? 1.0 : layer.KeepProbability;
                    }
                }
                } 
        }

        // Here we go through the Layers and modify each one's BatchSize so as to have its fields adapt tp the new dimensions it needs to.
        private int _batchSize;
 
        public int BatchSize{
            get { return _batchSize; }
            set
            {
                _batchSize = value;
                for (int i = 0; i < LayerNb; i++)
                {
                    Layers[i].BatchSize = _batchSize;
                }


            }
        }

        public Network(ILayer[] layers, int batchSize)
        {
            Layers = layers ?? throw new ArgumentNullException(nameof(layers));
            if (Layers.Length == 0)
            {
                throw new InvalidOperationException("The network must contain at least one layer");
            }
            LayerNb = Layers.Length;
            BatchSize = batchSize;
        }

        public void Propagate(Matrix<double> input)
        {
            Layers[0].Propagate(input);
            for (int i = 1; i < LayerNb; i++)
            {
                Layers[i].Propagate(Layers[i - 1].Activation);
            }
        }

        public void Learn(Matrix<double> lossFunctionGradient)
        {
            BackpropAndUpdate(OutputLayer, lossFunctionGradient);
            for (int i = LayerNb - 2; i >= 0; i--)
            {
                BackpropAndUpdate(Layers[i], Layers[i + 1].WeightedError);
            }
        }

        private void BackpropAndUpdate(ILayer layer, Matrix<double> outputLayerError)
        {
            layer.BackPropagate(outputLayerError);
            layer.UpdateParameters();
        }
    }
}