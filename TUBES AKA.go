package main

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"html/template"
	"log"
	"math"
	"math/rand"
	"net/http"
	"os"
	"strings"
	"time"
)

var embeddedIndexHTML string

var errNotImplemented = errors.New("algoritma perkalian matriks belum diimplementasikan (TODO)")

type FraudRequest struct {
	Algorithm  string      `json:"algorithm"`   // "iterative" atau "recursive"
	MatrixSize int         `json:"matrix_size"` // Ukuran matriks n x n
	MatrixA    [][]float64 `json:"matrix_a"`    // Matriks aliran/kecurigaan transaksi A (opsional)
	MatrixB    [][]float64 `json:"matrix_b"`    // Matriks bobot propagasi B (opsional)
}

type FraudResponse struct {
	Status          string      `json:"status"` // "ok", "todo", atau "error"
	Algorithm       string      `json:"algorithm"`
	MatrixSize      int         `json:"matrix_size"`
	ResultMatrix    [][]float64 `json:"result,omitempty"`
	MaxRiskScore    float64     `json:"max_risk_score"`
	ExecutionTimeMs float64     `json:"execution_time_ms"`
	ExecutionTime   string      `json:"execution_time"`
	Note            string      `json:"note"`
}

type BenchmarkRequest struct {
	Sizes     []int  `json:"sizes"`     // Contoh: [2, 4, 8, 16, 32, 64]
	Algorithm string `json:"algorithm"` // "iterative", "recursive", atau "both"
}

type BenchmarkRow struct {
	InputSize       int      `json:"input_size"`
	IterativeTimeMs *float64 `json:"iterative_time_ms"`
	RecursiveTimeMs *float64 `json:"recursive_time_ms"`
	MaxRiskScore    float64  `json:"max_risk_score"`
	Status          string   `json:"status"` // "ok", "partial", "todo", atau "error"
	Note            string   `json:"note,omitempty"`
}

type BenchmarkResponse struct {
	Status  string         `json:"status"`
	Results []BenchmarkRow `json:"results"`
	Message string         `json:"message"`
}

func multiplyIterative(A, B [][]float64) ([][]float64, error) {
	n := len(A)
	if !isValidSquareMatrix(A, n) || !isValidSquareMatrix(B, n) {
		return nil, errors.New("matriks A dan B harus berbentuk persegi n x n dengan n > 0")
	}

	C := make([][]float64, n)
	for i := 0; i < n; i++ {
		C[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			sum := 0.0
			for k := 0; k < n; k++ {
				sum += A[i][k] * B[k][j]
			}
			C[i][j] = sum
		}
	}
	return C, nil
}

func tambahKolom(A, B, C [][]float64, i, j, n int) [][]float64 {
	if j == n {
		return C
	}
	C[i][j] = A[i][j] + B[i][j]
	return tambahKolom(A, B, C, i, j+1, n)
}

func tambahBaris(A, B, C [][]float64, i, n int) [][]float64 {
	if i == n {
		return C
	}
	C[i] = make([]float64, n)
	C = tambahKolom(A, B, C, i, 0, n)
	return tambahBaris(A, B, C, i+1, n)
}

func tambahMatriks(A, B [][]float64, n int) [][]float64 {
	var C [][]float64
	C = make([][]float64, n)
	return tambahBaris(A, B, C, 0, n)
}

func kurangKolom(A, B, C [][]float64, i, j, n int) [][]float64 {
	if j == n {
		return C
	}
	C[i][j] = A[i][j] - B[i][j]
	return kurangKolom(A, B, C, i, j+1, n)
}

func kurangBaris(A, B, C [][]float64, i, n int) [][]float64 {
	if i == n {
		return C
	}
	C[i] = make([]float64, n)
	C = kurangKolom(A, B, C, i, 0, n)
	return kurangBaris(A, B, C, i+1, n)
}

func kurangMatriks(A, B [][]float64, n int) [][]float64 {
	var C [][]float64
	C = make([][]float64, n)
	return kurangBaris(A, B, C, 0, n)
}

func bagiBaris(M, M11, M12, M21, M22 [][]float64, i, mid int) {
	if i == mid {
		return
	}
	M11[i] = M[i][:mid]
	M12[i] = M[i][mid:]
	M21[i] = M[i+mid][:mid]
	M22[i] = M[i+mid][mid:]
	bagiBaris(M, M11, M12, M21, M22, i+1, mid)
}

func gabungBaris(C, C11, C12, C21, C22 [][]float64, i, mid int) {
	if i == mid {
		return
	}
	C[i] = append(append([]float64{}, C11[i]...), C12[i]...)
	C[i+mid] = append(append([]float64{}, C21[i]...), C22[i]...)
	gabungBaris(C, C11, C12, C21, C22, i+1, mid)
}

func RecursiveStrassen(A, B [][]float64, n int) [][]float64 {
	if n == 1 {
		return [][]float64{{A[0][0] * B[0][0]}}
	}

	var mid int
	mid = n / 2

	var A11, A12, A21, A22 [][]float64
	var B11, B12, B21, B22 [][]float64

	A11 = make([][]float64, mid)
	A12 = make([][]float64, mid)
	A21 = make([][]float64, mid)
	A22 = make([][]float64, mid)

	B11 = make([][]float64, mid)
	B12 = make([][]float64, mid)
	B21 = make([][]float64, mid)
	B22 = make([][]float64, mid)

	bagiBaris(A, A11, A12, A21, A22, 0, mid)
	bagiBaris(B, B11, B12, B21, B22, 0, mid)

	var M1, M2, M3, M4, M5, M6, M7 [][]float64
	M1 = RecursiveStrassen(tambahMatriks(A11, A22, mid), tambahMatriks(B11, B22, mid), mid)
	M2 = RecursiveStrassen(tambahMatriks(A21, A22, mid), B11, mid)
	M3 = RecursiveStrassen(A11, kurangMatriks(B12, B22, mid), mid)
	M4 = RecursiveStrassen(A22, kurangMatriks(B21, B11, mid), mid)
	M5 = RecursiveStrassen(tambahMatriks(A11, A12, mid), B22, mid)
	M6 = RecursiveStrassen(kurangMatriks(A21, A11, mid), tambahMatriks(B11, B12, mid), mid)
	M7 = RecursiveStrassen(kurangMatriks(A12, A22, mid), tambahMatriks(B21, B22, mid), mid)

	var C11, C12, C21, C22 [][]float64
	C11 = tambahMatriks(kurangMatriks(tambahMatriks(M1, M4, mid), M5, mid), M7, mid)
	C12 = tambahMatriks(M3, M5, mid)
	C21 = tambahMatriks(M2, M4, mid)
	C22 = tambahMatriks(kurangMatriks(tambahMatriks(M1, M3, mid), M2, mid), M6, mid)

	var C [][]float64
	C = make([][]float64, n)
	gabungBaris(C, C11, C12, C21, C22, 0, mid)
	return C
}

func multiplyStrassen(A, B [][]float64) ([][]float64, error) {
	var n, m int
	n = len(A)
	if !isValidSquareMatrix(A, n) || !isValidSquareMatrix(B, n) {
		return nil, errors.New("matriks A dan B harus berbentuk persegi n x n dengan n > 0")
	}

	m = nextPowerOfTwo(n)
	Apad, Bpad := A, B
	if m != n {
		Apad = padMatrix(A, m)
		Bpad = padMatrix(B, m)
	}

	Cpad := RecursiveStrassen(Apad, Bpad, m)
	if m != n {
		return unpadMatrix(Cpad, n), nil
	}
	return Cpad, nil
}

func generateFraudMatrix(n int, seedOffset int64) [][]float64 {
	rng := rand.New(rand.NewSource(42 + int64(n)*100 + seedOffset))
	matrix := make([][]float64, n)
	for i := 0; i < n; i++ {
		matrix[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			val := math.Round((0.05+rng.Float64()*0.95)*100) / 100
			matrix[i][j] = val
		}
	}
	return matrix
}

func cekBarisPersegi(m [][]float64, i, expectedSize int) bool {
	if i == len(m) {
		return true
	}
	if len(m[i]) != expectedSize {
		return false
	}
	return cekBarisPersegi(m, i+1, expectedSize)
}

func isValidSquareMatrix(m [][]float64, expectedSize int) bool {
	if len(m) != expectedSize || expectedSize <= 0 {
		return false
	}
	return cekBarisPersegi(m, 0, expectedSize)
}

func findMaxRiskScore(m [][]float64) float64 {
	maxVal := 0.0
	for i := range m {
		for j := range m[i] {
			if m[i][j] > maxVal {
				maxVal = m[i][j]
			}
		}
	}
	return math.Round(maxVal*10000) / 10000
}

func cariPangkatDua(n, p int) int {
	if p >= n {
		return p
	}
	return cariPangkatDua(n, p*2)
}

func nextPowerOfTwo(n int) int {
	return cariPangkatDua(n, 1)
}

func padBaris(M, padded [][]float64, i, newSize int) {
	if i == newSize {
		return
	}
	padded[i] = make([]float64, newSize)
	if i < len(M) {
		copy(padded[i], M[i])
	}
	padBaris(M, padded, i+1, newSize)
}

func padMatrix(M [][]float64, newSize int) [][]float64 {
	var padded [][]float64
	padded = make([][]float64, newSize)
	padBaris(M, padded, 0, newSize)
	return padded
}

func unpadBaris(M, res [][]float64, i, origSize int) {
	if i == origSize {
		return
	}
	res[i] = make([]float64, origSize)
	copy(res[i], M[i][:origSize])
	unpadBaris(M, res, i+1, origSize)
}

func unpadMatrix(M [][]float64, origSize int) [][]float64 {
	var res [][]float64
	res = make([][]float64, origSize)
	unpadBaris(M, res, 0, origSize)
	return res
}

// ============================================================================
// HTTP HANDLERS (BACKEND API)
// ============================================================================

func writeJSON(w http.ResponseWriter, statusCode int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(statusCode)
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		log.Printf("Gagal encode JSON: %v", err)
	}
}

func serveHome(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	if _, err := os.Stat("templates/index.html"); err == nil {
		tmpl, err := template.ParseFiles("templates/index.html")
		if err != nil {
			http.Error(w, "Gagal memuat halaman frontend: "+err.Error(), http.StatusInternalServerError)
			return
		}
		if err := tmpl.Execute(w, nil); err != nil {
			http.Error(w, "Gagal merender template: "+err.Error(), http.StatusInternalServerError)
		}
		return
	}

	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, _ = w.Write([]byte(embeddedIndexHTML))
}

func handleStatus(w http.ResponseWriter, r *http.Request) {
	sampleA := [][]float64{{1, 2}, {3, 4}}
	sampleB := [][]float64{{5, 6}, {7, 8}}

	_, errIter := multiplyIterative(sampleA, sampleB)
	_, errRec := multiplyStrassen(sampleA, sampleB)

	writeJSON(w, http.StatusOK, map[string]any{
		"server":              "ok",
		"iterative_ready":     errIter == nil,
		"recursive_ready":     errRec == nil,
		"iterative_is_todo":   errors.Is(errIter, errNotImplemented),
		"recursive_is_todo":   errors.Is(errRec, errNotImplemented),
	})
}

func measureExecutionMs(fn func() ([][]float64, error)) ([][]float64, float64, error) {
	const minMeasureDuration = 2 * time.Millisecond
	const maxReps = 10000

	start := time.Now()
	res, err := fn()
	elapsed := time.Since(start)
	if err != nil {
		return nil, 0, err
	}
	if elapsed >= minMeasureDuration {
		ms := float64(elapsed.Nanoseconds()) / 1e6
		return res, math.Round(ms*10000) / 10000, nil
	}	

	// Pada Windows, resolusi timer untuk operasi sangat cepat (< 1 ms) bisa terbaca 0.
	// Ulangi sebentar hingga total durasi terukur jelas, lalu ambil rata-rata per eksekusi.
	reps := 1
	totalStart := time.Now()
	for reps < maxReps && time.Since(totalStart) < minMeasureDuration {
		_, err = fn()
		if err != nil {
			return nil, 0, err
		}
		reps++
	}
	avgNs := float64(time.Since(totalStart).Nanoseconds()) / float64(reps)
	ms := avgNs / 1e6
	return res, math.Round(ms*10000) / 10000, nil
}

func handleDetectFraud(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, FraudResponse{
			Status: "error",
			Note:   "Metode tidak diizinkan, gunakan POST.",
		})
		return
	}

	var req FraudRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, FraudResponse{
			Status: "error",
			Note:   "Format JSON tidak valid: " + err.Error(),
		})
		return
	}

	if req.MatrixSize <= 0 {
		req.MatrixSize = 4
	}
	if req.MatrixSize > 512 {
		writeJSON(w, http.StatusBadRequest, FraudResponse{
			Status: "error",
			Note:   "Ukuran matriks uji tunggal dibatasi maksimal 512x512 agar server tidak hang.",
		})
		return
	}

	algo := strings.ToLower(strings.TrimSpace(req.Algorithm))
	if algo == "" {
		algo = "iterative"
	}
	if algo != "iterative" && algo != "recursive" {
		writeJSON(w, http.StatusBadRequest, FraudResponse{
			Status: "error",
			Note:   "Pilihan algorithm harus 'iterative' atau 'recursive'.",
		})
		return
	}

	matA := req.MatrixA
	matB := req.MatrixB
	if !isValidSquareMatrix(matA, req.MatrixSize) {
		matA = generateFraudMatrix(req.MatrixSize, 1)
	}
	if !isValidSquareMatrix(matB, req.MatrixSize) {
		matB = generateFraudMatrix(req.MatrixSize, 2)
	}

	var result [][]float64
	var elapsedMs float64
	var err error
	if algo == "iterative" {
		result, elapsedMs, err = measureExecutionMs(func() ([][]float64, error) {
			return multiplyIterative(matA, matB)
		})
	} else {
		result, elapsedMs, err = measureExecutionMs(func() ([][]float64, error) {
			return multiplyStrassen(matA, matB)
		})
	}

	if errors.Is(err, errNotImplemented) {
		writeJSON(w, http.StatusOK, FraudResponse{
			Status:        "todo",
			Algorithm:     algo,
			MatrixSize:    req.MatrixSize,
			ExecutionTime: "0 ms",
			Note:          "Fungsi perkalian matriks (" + algo + ") belum selesai dikerjakan. Lengkapi TODO di TUBES AKA.go.",
		})
		return
	}
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, FraudResponse{
			Status: "error",
			Note:   err.Error(),
		})
		return
	}

	resp := FraudResponse{
		Status:          "ok",
		Algorithm:       algo,
		MatrixSize:      req.MatrixSize,
		MaxRiskScore:    findMaxRiskScore(result),
		ExecutionTimeMs: elapsedMs,
		ExecutionTime:   fmt.Sprintf("%.4f ms", elapsedMs),
		Note:            "Propagasi skor kecurigaan fraud berhasil dihitung.",
	}
	if req.MatrixSize <= 12 {
		resp.ResultMatrix = result
	} else {
		resp.Note += " (Pratinjau matriks hasil disembunyikan untuk ukuran > 12x12.)"
	}

	writeJSON(w, http.StatusOK, resp)
}

func handleBenchmark(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, BenchmarkResponse{
			Status:  "error",
			Message: "Metode tidak diizinkan, gunakan POST.",
		})
		return
	}

	var req BenchmarkRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, BenchmarkResponse{
			Status:  "error",
			Message: "Format JSON tidak valid: " + err.Error(),
		})
		return
	}

	if len(req.Sizes) == 0 {
		req.Sizes = []int{2, 4, 8, 16, 32, 64}
	}

	algo := strings.ToLower(strings.TrimSpace(req.Algorithm))
	if algo == "" {
		algo = "both"
	}
	if algo != "iterative" && algo != "recursive" && algo != "both" {
		writeJSON(w, http.StatusBadRequest, BenchmarkResponse{
			Status:  "error",
			Message: "Pilihan algorithm harus 'iterative', 'recursive', atau 'both'.",
		})
		return
	}

	rows := make([]BenchmarkRow, 0, len(req.Sizes))
	todoCount := 0

	for _, n := range req.Sizes {
		if n <= 0 || n > 512 {
			rows = append(rows, BenchmarkRow{
				InputSize: n,
				Status:    "error",
				Note:      "Ukuran harus di antara 1 sampai 512.",
			})
			continue
		}

		matA := generateFraudMatrix(n, 1)
		matB := generateFraudMatrix(n, 2)
		row := BenchmarkRow{
			InputSize: n,
			Status:    "ok",
		}

		var notes []string
		hasTodo := false

		if algo == "iterative" || algo == "both" {
			resIter, ms, err := measureExecutionMs(func() ([][]float64, error) {
				return multiplyIterative(matA, matB)
			})
			if errors.Is(err, errNotImplemented) {
				hasTodo = true
				notes = append(notes, "Iteratif masih TODO")
			} else if err != nil {
				row.Status = "error"
				notes = append(notes, "Iteratif error: "+err.Error())
			} else {
				row.IterativeTimeMs = &ms
				row.MaxRiskScore = findMaxRiskScore(resIter)
			}
		}

		if algo == "recursive" || algo == "both" {
			resRec, ms, err := measureExecutionMs(func() ([][]float64, error) {
				return multiplyStrassen(matA, matB)
			})
			if errors.Is(err, errNotImplemented) {
				hasTodo = true
				notes = append(notes, "Strassen Rekursif masih TODO")
			} else if err != nil {
				row.Status = "error"
				notes = append(notes, "Strassen error: "+err.Error())
			} else {
				row.RecursiveTimeMs = &ms
				if row.MaxRiskScore == 0 {
					row.MaxRiskScore = findMaxRiskScore(resRec)
				}
			}
		}

		if hasTodo {
			todoCount++
			if row.IterativeTimeMs != nil || row.RecursiveTimeMs != nil {
				row.Status = "partial"
			} else {
				row.Status = "todo"
			}
		}
		if len(notes) > 0 {
			row.Note = strings.Join(notes, "; ")
		}
		rows = append(rows, row)
	}

	overallStatus := "ok"
	msg := "Benchmark running time selesai dijalankan."
	if todoCount == len(rows) && len(rows) > 0 {
		overallStatus = "todo"
		msg = "Algoritma perkalian matriks di backend belum selesai dikerjakan (TODO). Lengkapi multiplyIterative dan multiplyStrassen di TUBES AKA.go."
	} else if todoCount > 0 {
		overallStatus = "partial"
		msg = "Sebagian algoritma masih berupa TODO di TUBES AKA.go."
	}

	writeJSON(w, http.StatusOK, BenchmarkResponse{
		Status:  overallStatus,
		Results: rows,
		Message: msg,
	})
}

func main() {
	http.HandleFunc("/", serveHome)
	http.HandleFunc("/api/status", handleStatus)
	http.HandleFunc("/api/detect", handleDetectFraud)
	http.HandleFunc("/api/benchmark", handleBenchmark)

	addr := ":8080"
	log.Printf("Server TUBES AKA berjalan di http://localhost%s", addr)
	if err := http.ListenAndServe(addr, nil); err != nil {
		log.Fatalf("Gagal menjalankan server: %v", err)
	}
}
