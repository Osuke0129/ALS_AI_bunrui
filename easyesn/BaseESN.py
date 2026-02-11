import numpy as np
import progressbar
from easyesn import backend as B

class BaseESN(object):
    def __init__(
        self,
        n_input,
        n_reservoir,
        n_output,
        spectralRadius=1.0,
        noiseLevel=0.01,
        inputScaling=None,
        leakingRate=1.0,
        feedbackScaling=1.0,
        reservoirDensity=0.2,
        randomSeed=None,
        out_activation=lambda x: x,
        out_inverse_activation=lambda x: x,
        weightGeneration="naive",
        bias=1.0,
        outputBias=1.0,
        outputInputScaling=1.0,
        feedback=False,
        inputDensity=1.0,
        activation=B.tanh,
        activationDerivative=lambda x: 1.0 / B.cosh(x) ** 2,
    ):
        self.n_input = n_input
        self.n_reservoir = n_reservoir
        self.n_output = n_output

        self._spectralRadius = spectralRadius
        self._noiseLevel = noiseLevel
        self._reservoirDensity = reservoirDensity
        self._leakingRate = leakingRate
        self._feedbackScaling = feedbackScaling
        self._inputDensity = inputDensity
        
        self._bias = bias
        self._outputBias = outputBias
        self._outputInputScaling = outputInputScaling
        
        self.out_activation = out_activation
        self.out_inverse_activation = out_inverse_activation
        self.activation = activation
        self.activationDerivative = activationDerivative

        if randomSeed is not None:
            B.seed(randomSeed)

        # 重み行列の初期化
        self._createReservoir(weightGeneration, feedback)
        self._createInputMatrix() # 解析時に不足していた呼び出しを追加

        if inputScaling is not None:
            self._WInput *= inputScaling

    def _createInputMatrix(self):
        # 入力層からリザバー層への重み行列 (n_reservoir x (1 + n_input))
        # 1はバイアス項分
        self._WInput = B.array(B.rand(self.n_reservoir, 1 + self.n_input) - 0.5)
        
        if self._inputDensity < 1.0:
            mask = B.rand(self.n_reservoir, 1 + self.n_input) > self._inputDensity
            self._WInput[mask] = 0.0

    def _createReservoir(self, weightGeneration, feedback):
        if weightGeneration == "naive":
            self._W = B.array(B.rand(self.n_reservoir, self.n_reservoir) - 0.5)
            mask = B.rand(self.n_reservoir, self.n_reservoir) > self._reservoirDensity
            self._W[mask] = 0.0

            # スペクトル半径の調整
            eigenvalues = B.abs(B.eigenval(self._W)[0])
            self._W *= self._spectralRadius / B.max(eigenvalues)

        elif weightGeneration == "SORM":
            # 決定論的な回転行列を用いた初期化
            self._W = B.identity(self.n_reservoir)
            number_nonzero_elements = self._reservoirDensity * self.n_reservoir * self.n_reservoir
            while B.count_nonzero(self._W) < number_nonzero_elements:
                Q = self.create_random_rotation_matrix()
                self._W = B.dot(Q, self._W)
            self._W *= self._spectralRadius
        else:
            raise ValueError("weightGeneration must be 'naive' or 'SORM'")

        if feedback:
            self._WFeedback = B.rand(self.n_reservoir, 1 + self.n_output) - 0.5
            self._WFeedback *= self._feedbackScaling

    def create_random_rotation_matrix(self):
        n = self.n_reservoir
        # QR分解を用いたランダム回転行列の生成
        H = B.rand(n, n)
        Q, R = B.qr(H)
        return Q
    
    def resetState(self):
        # 内部状態 x をゼロで初期化する
        self._x = B.zeros_like(self._x)

    def propagate(self, inputData,outputData=None, transientTime=0, verbose=0):
        inputLength = len(inputData)
        
        # 内部状態の初期化 (n_reservoir x 1)
        x = B.zeros((self.n_reservoir, 1))
        
        # 状態行列 X の準備: (bias + input + reservoir) x (time - transient)
        X = B.zeros((1 + self.n_input + self.n_reservoir, inputLength - transientTime))

        if verbose:
            bar = progressbar.ProgressBar(max_value=inputLength)

        for t in range(inputLength):
            # 現在の入力を整形 (n_input x 1)
            u = B.array(inputData[t]).reshape(self.n_input, 1)
            
            # バイアスを結合した入力ベクトル
            u_augmented = B.vstack((B.array([[self._bias]]), u))
            
            # --- 状態更新式 (ここが最も重要です) ---
            # 1. 線形結合: W_in * u + W * x
            pre_activation = B.dot(self._WInput, u_augmented) + B.dot(self._W, x)
            
            # 2. 非線形変換とノイズの付与
            if self._noiseLevel > 0:
                pre_activation += self._noiseLevel * (B.rand(self.n_reservoir, 1) - 0.5)
            
            x_target = self.activation(pre_activation)
            
            # 3. リーキングレートの適用 (Leaky-Integrator ESN)
            x = (1.0 - self._leakingRate) * x + self._leakingRate * x_target
            
            # 過渡期（transientTime）を過ぎたら状態を保存
            if t >= transientTime:
                # 出力用の状態ベクトル: [出力バイアス, スケーリング済み入力, リザバー状態]
                X[:, t - transientTime] = B.vstack((
                    B.array([[self._outputBias]]),
                    self._outputInputScaling * u,
                    x
                ))[:, 0]

            if verbose:
                bar.update(t)

        return X