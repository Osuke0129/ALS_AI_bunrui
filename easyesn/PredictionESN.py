from .BaseESN import BaseESN # BaseESNをインポート
from easyesn import backend as B
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
import progressbar
import numpy as np # NumPyは fit メソッド内で使用されるため追加

# 新たに追加：lambda 関数を通常の関数に置き換え
def identity_activation(x):
    return x

def identity_inverse_activation(x):
    return x

def activation_derivative(x):
    return 1.0 / B.cosh(x) ** 2


class PredictionESN(BaseESN):
    def __init__(
        self,
        n_input,
        n_reservoir,
        n_output,
        spectralRadius=1.0,
        noiseLevel=0.0,
        inputScaling=None,
        leakingRate=1.0,
        feedbackScaling=1.0,
        reservoirDensity=0.2,
        randomSeed=None,
        out_activation=identity_activation,
        out_inverse_activation=identity_inverse_activation,
        weightGeneration="naive",
        bias=1.0,
        outputBias=1.0,
        feedback=False,
        outputInputScaling=1.0,
        inputDensity=1.0,
        solver="pinv",
        regressionParameters=None,
        activation=B.tanh,
        activationDerivative=activation_derivative,
    ):
        # super() で親クラスの初期化
        super(PredictionESN, self).__init__(
            n_input=n_input,
            n_reservoir=n_reservoir,
            n_output=n_output,
            spectralRadius=spectralRadius,
            noiseLevel=noiseLevel,
            inputScaling=inputScaling,
            leakingRate=leakingRate,
            feedbackScaling=feedbackScaling,
            reservoirDensity=reservoirDensity,
            randomSeed=randomSeed,
            feedback=feedback,
            out_activation=out_activation,
            out_inverse_activation=out_inverse_activation,
            weightGeneration=weightGeneration,
            bias=bias,
            outputBias=outputBias,
            outputInputScaling=outputInputScaling,
            inputDensity=inputDensity,
            activation=activation,
            activationDerivative=activationDerivative,
        )

        # solver とそのパラメータを保持
        if regressionParameters is None:
            regressionParameters = {}
        self._solver = solver
        self._regressionParameters = regressionParameters

        # リザバー状態ベクトル（リザバーのみ）
        self._x = B.zeros((self.n_reservoir, 1))

        # randomSeed属性を保存
        self.randomSeed = randomSeed

    
    def fit(
        self,
        inputData,
        outputData,
        transientTime="AutoReduce",
        transientTimeCalculationEpsilon=1e-3,
        transientTimeCalculationLength=20,
        verbose=0,
    ):
        # ★★★ 修正箇所: NumPy配列をリストに変換するパッチ (AttributeError回避のため) ★★★
        # train.pyでNumPy配列を渡した場合、ここでリストに変換してValueErrorを回避
        if isinstance(inputData, np.ndarray) and len(inputData.shape) == 3:
             inputData = [seq for seq in inputData]
             outputData = [seq for seq in outputData]


        # 入力データの検証
        if self.n_input != 0:
            # 配列またはリストのチェック (リストの場合も一時的にNumPy配列としてチェック)
            inputData_check = np.array(inputData)
            outputData_check = np.array(outputData)
            
            if len(inputData_check.shape) == 3 and len(outputData_check.shape) > 1:
                if inputData_check.shape[0] != outputData_check.shape[0]:
                    raise ValueError(
                        f"Amount of input and output datasets is not equal - {inputData_check.shape[0]} != {outputData_check.shape[0]}"
                    )
                if inputData_check.shape[1] != outputData_check.shape[1]:
                    raise ValueError(
                        f"Amount of input and output time steps is not equal - {inputData_check.shape[1]} != {outputData_check.shape[1]}"
                    )
            else:
                if inputData_check.shape[0] != outputData_check.shape[0]:
                    raise ValueError(
                        f"Amount of input and output time steps is not equal - {inputData_check.shape[0]} != {outputData_check.shape[0]}"
                    )
        else:
            if inputData is not None:
                raise ValueError(
                    "n_input has been set to zero. Therefore, the given inputData will not be used."
                )

        # B.array() に渡すことで NumPy配列に戻る (Bはbackend)
        if inputData is not None:
            inputData = B.array(inputData)
        if outputData is not None:
            outputData = B.array(outputData)

        # 出力データの形状を (N, T, n_output) にそろえる
        if len(outputData.shape) <= 2:
            outputData = outputData.reshape((1, -1, self.n_output))

        # 入力は (N, T, n_input) のまま扱うので reshape は不要
        self.resetState()

        # 自動過渡時間計算
        if transientTime == "Auto":
            transientTime = self.calculateTransientTime(
                inputData[0],
                outputData[0],
                transientTimeCalculationEpsilon,
                transientTimeCalculationLength,
            )

        if transientTime == "AutoReduce":
            # 1次元入力のときだけ自動調整
            if (inputData is None and outputData.shape[2] == 1) or (
                inputData is not None and inputData.shape[2] == 1
            ):
                transientTime = self.calculateTransientTime(
                    inputData[0],
                    outputData[0],
                    transientTimeCalculationEpsilon,
                    transientTimeCalculationLength,
                )
                transientTime = self.reduceTransientTime(
                    inputData[0], outputData[0], transientTime
                )
            else:
                print("Transient time reduction is supported only for 1-dimensional input.")

            transientTime = min(transientTime, inputData.shape[1] - 1)

        if transientTime >= inputData.shape[1]:
            print(
                f"Warning: transientTime ({transientTime}) is too large for the input data shape. Adjusting transientTime."
            )
            transientTime = inputData.shape[1] - 1

        partialLength = inputData.shape[1] - transientTime
        if partialLength <= 0:
            raise ValueError(
                f"Invalid partialLength calculation: {partialLength}. transientTime ({transientTime}) is too large for the input data shape."
            )

        totalLength = inputData.shape[0] * partialLength
        if totalLength <= 0:
            raise ValueError(
                f"Invalid totalLength calculation: {totalLength}. Check the dimensions of inputData and transientTime."
            )

        self._X = B.empty((1 + self.n_input + self.n_reservoir, totalLength))

        if verbose > 0:
            bar = progressbar.ProgressBar(
                max_value=totalLength, redirect_stdout=True, poll_interval=0.0001
            )
            bar.update(0)

        # 各系列を ESN に通して状態行列 X を作る
        for i in range(inputData.shape[0]):
            if inputData is not None:
                # sequence: (T, n_input)
                sequence = inputData[i]
                self._X[:, i * partialLength : (i + 1) * partialLength] = self.propagate(
                    sequence, outputData[i], transientTime, verbose - 1
                )
            else:
                self._X[:, i * partialLength : (i + 1) * partialLength] = self.propagate(
                    None, outputData[i], transientTime, verbose - 1
                )
            if verbose > 0:
                bar.update(i)
        if verbose > 0:
            bar.finish()

        # 目標値行列 Y_target を作成
        Y_target = B.empty((outputData.shape[2], totalLength))
        for i in range(inputData.shape[0]):
            Y_target[:, i * partialLength : (i + 1) * partialLength] = (
                self.out_inverse_activation(outputData[i]).T[:, transientTime:]
            )

        # 出力重み WOut の計算
        if self._solver == "pinv":
            self._WOut = B.dot(Y_target, B.pinv(self._X))
            train_prediction = self.out_activation((B.dot(self._WOut, self._X)).T)

        elif self._solver == "lsqr":
            X_T = self._X.T
            self._WOut = B.dot(
                B.dot(Y_target, X_T),
                B.inv(
                    B.dot(self._X, X_T)
                    + self._regressionParameters.get("alpha", 0.0)
                    * B.identity(1 + self.n_input + self.n_reservoir)
                ),
            )
            train_prediction = self.out_activation(B.dot(self._WOut, self._X).T)

        elif self._solver in ["sklearn_auto", "sklearn_lsqr", "sklearn_sag", "sklearn_svd"]:
            mode = self._solver[8:]
            params = dict(self._regressionParameters)
            params["solver"] = mode
            self._ridgeSolver = Ridge(**params)

            self._ridgeSolver.fit(self._X.T, Y_target.T)
            train_prediction = self.out_activation(self._ridgeSolver.predict(self._X.T))

        elif self._solver in ["sklearn_svr", "sklearn_svc"]:
            self._ridgeSolver = SVR(**self._regressionParameters)
            self._ridgeSolver.fit(self._X.T, Y_target.T.flatten())
            train_prediction = self.out_activation(self._ridgeSolver.predict(self._X.T))

        else:
            raise ValueError(f"Unknown solver type: {self._solver}")

        # トレーニング誤差の計算
        outputData_flat = outputData[:, transientTime:, :].reshape(totalLength, -1)
        training_error = B.sqrt(B.mean((train_prediction - outputData_flat) ** 2))
        return training_error