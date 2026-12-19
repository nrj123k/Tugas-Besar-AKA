package main

import (
	"bytes"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestMultiplyIterativeMatchesStrassen(t *testing.T) {
	sizes := []int{1, 2, 3, 4, 5, 8, 10, 16, 32, 64}
	for _, n := range sizes {
		A := generateFraudMatrix(n, 1)
		B := generateFraudMatrix(n, 2)

		resIter, err := multiplyIterative(A, B)
		if err != nil {
			t.Fatalf("size %d iterative error: %v", n, err)
		}
		resStrassen, err := multiplyStrassen(A, B)
		if err != nil {
			t.Fatalf("size %d strassen error: %v", n, err)
		}

		if len(resIter) != n || len(resStrassen) != n {
			t.Fatalf("size %d length mismatch: iter=%d strassen=%d", n, len(resIter), len(resStrassen))
		}

		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				if math.Abs(resIter[i][j]-resStrassen[i][j]) > 1e-9 {
					t.Fatalf("size %d mismatch at [%d][%d]: iter=%v strassen=%v", n, i, j, resIter[i][j], resStrassen[i][j])
				}
			}
		}
	}
}

func TestBenchmarkAndStatusEndpoints(t *testing.T) {
	reqStatus := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	recStatus := httptest.NewRecorder()
	handleStatus(recStatus, reqStatus)
	if recStatus.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/status, got %d", recStatus.Code)
	}
	var st map[string]any
	if err := json.Unmarshal(recStatus.Body.Bytes(), &st); err != nil {
		t.Fatalf("invalid JSON from /api/status: %v", err)
	}
	if st["iterative_ready"] != true || st["recursive_ready"] != true {
		t.Fatalf("expected both algorithms ready, got %+v", st)
	}

	body := bytes.NewBufferString(`{"sizes":[2,4,8,16,32,64],"algorithm":"both"}`)
	reqBench := httptest.NewRequest(http.MethodPost, "/api/benchmark", body)
	recBench := httptest.NewRecorder()
	handleBenchmark(recBench, reqBench)
	if recBench.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/benchmark, got %d", recBench.Code)
	}
	var benchResp BenchmarkResponse
	if err := json.Unmarshal(recBench.Body.Bytes(), &benchResp); err != nil {
		t.Fatalf("invalid JSON from /api/benchmark: %v", err)
	}
	if benchResp.Status != "ok" {
		t.Fatalf("expected status 'ok', got %q (%s)", benchResp.Status, benchResp.Message)
	}
	for _, row := range benchResp.Results {
		if row.IterativeTimeMs == nil || row.RecursiveTimeMs == nil {
			t.Fatalf("expected non-nil timings for size %d, got %+v", row.InputSize, row)
		}
		t.Logf("n=%2d | Iter=%.4f ms | Strassen=%.4f ms | MaxRisk=%.4f",
			row.InputSize, *row.IterativeTimeMs, *row.RecursiveTimeMs, row.MaxRiskScore)
	}
}
