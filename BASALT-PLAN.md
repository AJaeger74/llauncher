# Basalt Integration Plan
## llauncher / Basalt v0.7.0

**Author:** Hermes  
**Date:** 2026-12-06  
**Status:** Draft

---

## Executive Summary

This document outlines the integration plan for Basalt v0.7.0 (a local inference engine) into llauncher's orchestration framework. Basalt provides a lightweight, configurable server for large language models with support for multiple model families including Qwen, DeepSeek, Gemma, and GLM.

---

## Current State Analysis

### Basalt Structure
```
basalt-v0.7.0-linux-x64/
├── serve/
│   ├── api/
│   │   ├── openai.py        # OpenAI-compatible API endpoints
│   │   └── anthropic.py     # Anthropic-compatible API endpoints
│   ├── models/
│   │   ├── deepseek41.py    # DeepSeek model family
│   │   ├── ernie55.py       # ERNIE model family
│   │   ├── gemma4.py        # Gemma model family
│   │   └── glm5next.py      # GLM model family
│   ├── engine/
│   │   ├── process.py       # Process management
│   │   ├── flags.py         # CLI flags configuration
│   │   └── console.py       # Console output handling
│   ├── config.py            # Configuration management
│   ├── service.py           # Service lifecycle
│   └── startup.py           # Startup sequences
├── tools/
│   ├── tokenizer.py         # Tokenizer utilities
│   └── model_file.py        # Model file handling
├── web/
│   ├── app.css              # Web interface styles
│   └── app.js               # Web interface logic
└── README.md                # Documentation
```

### Key Features
- **Multiple Model Families:** Qwen, DeepSeek, Gemma, GLM support
- **API Compatibility:** OpenAI and Anthropic API formats
- **Configuration:** JSON-based configuration with CLI support
- **Monitoring:** Built-in health checks and metrics
- **Process Management:** Graceful startup and shutdown

---

## Integration Architecture

### Component Mapping

| Basalt Component | llauncher Integration |
|------------------|----------------------|
| CLI (bin/basalt) | launch_cmd |
| Config JSON | params system |
| Model files | model registry |
| Server | health checks |
| Metrics | monitoring |

### Configuration Schema

```yaml
# llauncher configuration format
profiles:
  basalt-qwen:
    engine: basalt
    launch_cmd: "basalt serve --config {{config_file}}"
    params:
      model_family: qwen
      n_ctx: 4096
      n_batch: 512
      n_gpu_layers: -1
      gpu_mode: tensor
    health_check:
      endpoint: "/health"
      interval: 30s
      timeout: 5s
    metrics:
      enabled: true
      format: prometheus
```

---

## Implementation Phases

### Phase 1: Discovery & Analysis (Week 1)

#### Objectives
- Analyze Basalt structure and components
- Document API endpoints and configuration options
- Map CLI interface to llauncher parameters
- Identify integration requirements

#### Deliverables
- [x] Structure analysis complete
- [x] Configuration schema documented
- [ ] CLI parameter mapping defined
- [ ] API endpoint inventory

### Phase 2: Configuration Templates (Week 2)

#### Objectives
- Create configuration templates for each model family
- Define parameter validation schemas
- Set up environment configuration
- Document configuration options

#### Deliverables
- [ ] Qwen configuration template
- [ ] DeepSeek configuration template
- [ ] Gemma configuration template
- [ ] GLM configuration template
- [ ] Validation schemas

### Phase 3: Engine Integration (Week 3)

#### Objectives
- Implement ProcessEngine wrapper for llauncher
- Create health check endpoints
- Set up process lifecycle management
- Implement metrics collection

#### Deliverables
- [ ] ProcessEngine integration module
- [ ] Health check implementation
- [ ] Metrics collection endpoints
- [ ] Error handling framework

### Phase 4: Model Management (Week 4)

#### Objectives
- Implement model file discovery and validation
- Create model registry integration
- Set up GGUF format verification
- Implement model family detection

#### Deliverables
- [ ] Model discovery service
- [ ] Family detection logic
- [ ] Validation scripts
- [ ] Registry integration layer

### Phase 5: Monitoring & Observability (Week 5)

#### Objectives
- Implement Prometheus metrics endpoints
- Set up token throughput tracking
- Add latency measurement
- Create error rate monitoring

#### Deliverables
- [ ] Metrics collection module
- [ ] Dashboard configuration
- [ ] Alert definitions
- [ ] Log aggregation setup

### Phase 6: Testing & Validation (Week 6)

#### Objectives
- Create unit tests for configuration parsing
- Implement integration tests for process management
- Add API endpoint validation tests
- Set up performance benchmarking

#### Deliverables
- [ ] Test suite documentation
- [ ] Benchmarking reports
- [ ] Performance metrics
- [ ] Validation checklist

---

## Technical Specifications

### Process Management Protocol

```
Start: INFO lines, then READY <ctx> [stop]
Generation: GEN <max_new> <ids> -> T <id> lines, then DONE
Batch: BGEN <slot> -> BT <slot> <id>, then BDONE <slot>
Status: VRAM [mib] -> VRAM k=v
Control: STOP, QUIT
```

### Health Check Endpoints

```
GET /health
  - Process alive status
  - Model loaded status
  - Memory usage
  - Response time

GET /v1/models
  - Available models
  - Model status
  - Load state
```

### Metrics Format

```
# Prometheus format
basalt_request_count_total
basalt_request_duration_seconds
basalt_token_count_total
basalt_error_count_total
basalt_memory_usage_bytes
```

---

## Configuration Templates

### Qwen Template
```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen3.8-FN-GGUF/model.gguf",
      "gpu": "0",
      "kv": "q4_0"
    }
  ],
  "engine": {
    "n_ctx": 4096,
    "n_batch": 512,
    "n_gpu_layers": -1,
    "gpu_mode": "tensor"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8080
  }
}
```

### DeepSeek Template
```json
{
  "version": 2,
  "models": [
    {
      "model": "models/DeepSeek-V4.1-Flash/model.gguf",
      "gpu": "0,1",
      "kv": "q8_0"
    }
  ],
  "engine": {
    "n_ctx": 8192,
    "n_batch": 1024,
    "n_gpu_layers": -1,
    "gpu_mode": "pipeline"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8080
  }
}
```

---

## Risk Assessment

### Technical Risks

| Risk | Impact | Probability | Mitigation |
|------|--------|-------------|------------|
| Model compatibility issues | High | Medium | Thorough testing across families |
| Process stability | Medium | Low | Robust error handling and recovery |
| Performance bottlenecks | Medium | Medium | Benchmarking and optimization |
| Configuration complexity | Low | Medium | Comprehensive validation |

### Mitigation Strategies

1. **Comprehensive Testing**
   - Unit tests for all components
   - Integration tests with real models
   - Performance benchmarking

2. **Error Handling**
   - Graceful degradation
   - Automatic recovery
   - Detailed logging

3. **Monitoring**
   - Health check endpoints
   - Metrics collection
   - Alert systems

---

## Success Criteria

### Functional Requirements
- [ ] All model families load successfully
- [ ] API endpoints respond correctly
- [ ] Health checks operate reliably
- [ ] Metrics collection works
- [ ] Error handling and recovery functional

### Performance Requirements
- [ ] Token generation throughput meets targets
- [ ] Memory usage within bounds
- [ ] Response times within acceptable ranges
- [ ] Concurrent request handling stable

### Integration Requirements
- [ ] Configuration management intuitive
- [ ] Monitoring dashboards functional
- [ ] Documentation complete
- [ ] Deployment process smooth

---

## Timeline

```
Week 1: Foundation
├── Environment setup
├── Basic configuration system
├── Simple process management
└── Health check endpoints

Week 2: Core Integration
├── ProcessEngine wrapper
├── Model discovery logic
├── Configuration templates
└── Error handling

Week 3: Advanced Features
├── Metrics collection
├── Load balancing support
├── Advanced monitoring
└── Performance optimization

Week 4: Validation and Polish
├── Comprehensive testing
├── Documentation
├── Performance tuning
└── Deployment preparation
```

---

## Next Steps

1. **Immediate Actions**
   - Review and approve this plan
   - Set up development environment
   - Create initial configuration templates

2. **First Implementation**
   - Implement ProcessEngine wrapper
   - Create health check endpoints
   - Set up basic metrics collection

3. **Testing Phase**
   - Create test suite
   - Validate with real models
   - Performance benchmarking

---

## References

- Basalt Documentation: `/home/hermes/hermes/dev/llauncher/basalt-analysis/basalt-v0.7.0-linux-x64/README.md`
- Configuration Schema: `basalt_integration.py`
- Example Usage: `basalt_examples.py`
- Test Suite: `basalt_integration_test.py`

---

## Appendix

### A. Configuration Examples

See `basalt_integration.py` for complete configuration examples.

### B. API Endpoints

- `/health` - Health check
- `/v1/models` - Model listing
- `/v1/completions` - Text completion
- `/v1/chat/completions` - Chat completion

### C. Metrics

- Request rate and throughput
- Token generation speed
- Memory/VRAM usage
- Error rates by type
- Queue depth and latency

---

**Document Control**

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-12-06 | Hermes | Initial draft |

---

*End of Basalt Integration Plan*
