const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// pte: ExecuTorch program (native), onnx: ONNX model (web only: required solely by runtime.web.ts,
// so native bundles never include it), kbj: bundled medical library
config.resolver.assetExts.push('pte', 'onnx', 'kbj');

module.exports = config;
