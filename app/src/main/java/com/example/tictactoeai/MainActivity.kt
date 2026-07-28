package com.example.tictactoeai

import android.os.Bundle
import android.widget.Button
import android.widget.GridLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader

class MainActivity : AppCompatActivity() {

    // Board: 0 = empty, 1 = "X", -1 = "O"
    private val board = IntArray(9)
    private var gameOver = false
    private lateinit var buttons: List<Button>
    private lateinit var statusText: TextView

    // Which symbol the human currently controls (can flip via "Switch Sides")
    private var humanSymbol = 1

    // Whose turn it is right now — X always moves first in a fresh game,
    // independent of which symbol the human happens to control
    private var currentTurn = 1

    // Network weights, loaded from assets/weights.json
    private lateinit var fc1Weight: Array<FloatArray> // shape [32][9]
    private lateinit var fc1Bias: FloatArray           // shape [32]
    private lateinit var fc2Weight: Array<FloatArray> // shape [9][32]
    private lateinit var fc2Bias: FloatArray           // shape [9]

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.statusText)
        val grid = findViewById<GridLayout>(R.id.boardGrid)
        buttons = (0 until 9).map { i -> grid.getChildAt(i) as Button }

        loadWeights()
        resetBoard()

        buttons.forEachIndexed { index, button ->
            button.setOnClickListener { onCellClicked(index) }
        }

        findViewById<Button>(R.id.resetButton).setOnClickListener { resetBoard() }
        findViewById<Button>(R.id.switchSidesButton).setOnClickListener { switchSides() }
    }

    // ---------------------------------------------------------
    // Load weights exported from PyTorch (see export_weights.py)
    // ---------------------------------------------------------
    private fun loadWeights() {
        val json = assets.open("weights.json").use { stream ->
            BufferedReader(InputStreamReader(stream)).readText()
        }
        val obj = JSONObject(json)

        fc1Weight = to2D(obj.getJSONArray("fc1_weight"))
        fc1Bias = to1D(obj.getJSONArray("fc1_bias"))
        fc2Weight = to2D(obj.getJSONArray("fc2_weight"))
        fc2Bias = to1D(obj.getJSONArray("fc2_bias"))
    }

    private fun to1D(arr: JSONArray): FloatArray {
        return FloatArray(arr.length()) { i -> arr.getDouble(i).toFloat() }
    }

    private fun to2D(arr: JSONArray): Array<FloatArray> {
        return Array(arr.length()) { i -> to1D(arr.getJSONArray(i)) }
    }

    // ---------------------------------------------------------
    // Forward pass: 9 -> hidden (ReLU) -> 9
    // Mirrors: TicTacNet.forward() in the PyTorch training code
    // ---------------------------------------------------------
    private fun forward(input: FloatArray): FloatArray {
        val hiddenSize = fc1Bias.size
        val hidden = FloatArray(hiddenSize)
        for (j in 0 until hiddenSize) {
            var sum = fc1Bias[j]
            for (i in 0 until 9) {
                sum += fc1Weight[j][i] * input[i]
            }
            hidden[j] = if (sum > 0f) sum else 0f // ReLU
        }

        val output = FloatArray(9)
        for (k in 0 until 9) {
            var sum = fc2Bias[k]
            for (j in 0 until hiddenSize) {
                sum += fc2Weight[k][j] * hidden[j]
            }
            output[k] = sum
        }
        return output
    }

    // ---------------------------------------------------------
    // Game logic (mirrors the Python env's check_winner / legal moves)
    // ---------------------------------------------------------
    private fun legalMoves(): List<Int> = (0 until 9).filter { board[it] == 0 }

    private fun checkWinner(): Int? {
        val lines = arrayOf(
            intArrayOf(0, 1, 2), intArrayOf(3, 4, 5), intArrayOf(6, 7, 8),
            intArrayOf(0, 3, 6), intArrayOf(1, 4, 7), intArrayOf(2, 5, 8),
            intArrayOf(0, 4, 8), intArrayOf(2, 4, 6)
        )
        for (line in lines) {
            val a = line[0]; val b = line[1]; val c = line[2]
            if (board[a] != 0 && board[a] == board[b] && board[b] == board[c]) {
                return board[a]
            }
        }
        if (board.none { it == 0 }) return 0 // draw
        return null // game still ongoing
    }

    // ---------------------------------------------------------
    // Turn handling
    // ---------------------------------------------------------

    private fun onCellClicked(index: Int) {
        if (gameOver || board[index] != 0) return
        if (currentTurn != humanSymbol) return // not the human's turn right now

        board[index] = currentTurn
        updateButton(index)

        val result = checkWinner()
        if (result != null) {
            finishGame(result)
            return
        }

        currentTurn = -currentTurn
        maybeLetAiMove()
    }

    // Plays the AI's move if it's currently the AI's turn. Safe to call
    // any time turn/side state changes (after a human move, or right
    // after a side switch).
    private fun maybeLetAiMove() {
        if (gameOver) return
        if (currentTurn == humanSymbol) {
            updateStatus()
            return
        }

        // Board is multiplied by currentTurn so the AI always sees its
        // own pieces as +1, matching the perspective convention used
        // during training (TicTacToeEnv.get_state()).
        val aiInput = FloatArray(9) { i -> board[i] * currentTurn.toFloat() }
        val qValues = forward(aiInput)

        val legal = legalMoves()
        if (legal.isEmpty()) return // shouldn't happen — a draw would already have ended the game

        var bestAction = legal[0]
        var bestValue = Float.NEGATIVE_INFINITY
        for (a in legal) {
            if (qValues[a] > bestValue) {
                bestValue = qValues[a]
                bestAction = a
            }
        }
        board[bestAction] = currentTurn
        updateButton(bestAction)

        val result = checkWinner()
        if (result != null) {
            finishGame(result)
            return
        }

        currentTurn = -currentTurn
        updateStatus()
    }

    // Hands the current turn's symbol over to the AI, and the human
    // takes on the opposite symbol going forward. Only allowed on the
    // human's own turn (matches "click during their turn" in the spec).
    private fun switchSides() {
        if (gameOver) return
        if (currentTurn != humanSymbol) return // only during the human's own turn

        humanSymbol = -humanSymbol
        updateStatus()
        maybeLetAiMove() // AI now plays the turn the human just gave up
    }

    private fun updateButton(index: Int) {
        buttons[index].text = when (board[index]) {
            1 -> "X"
            -1 -> "O"
            else -> ""
        }
    }

    private fun updateStatus() {
        if (gameOver) return
        val symbol = if (humanSymbol == 1) "X" else "O"
        statusText.text = "Your move ($symbol)"
    }

    private fun finishGame(result: Int) {
        gameOver = true
        statusText.text = when {
            result == 0 -> "It's a tie!"
            result == humanSymbol -> "You win!"
            else -> "AI wins!"
        }
    }

    private fun resetBoard() {
        for (i in 0 until 9) board[i] = 0
        gameOver = false
        humanSymbol = 1
        currentTurn = 1
        buttons.forEach { it.text = "" }
        statusText.text = "Your move (X)"
    }
}
