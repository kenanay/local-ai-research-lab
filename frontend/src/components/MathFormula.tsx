'use client';

import React, { useMemo } from 'react';
import katex from 'katex';

interface MathFormulaProps {
  formula: string;
  displayMode?: boolean;
  className?: string;
}

/**
 * Renders LaTeX formulas using KaTeX with safe fallback to monospace text.
 */
export function MathFormula({
  formula,
  displayMode = false,
  className = '',
}: MathFormulaProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(formula, {
        displayMode,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return '';
    }
  }, [formula, displayMode]);

  if (!html) {
    return <code className={`font-mono text-indigo-300 ${className}`}>{formula}</code>;
  }

  return (
    <span
      className={`katex-formula ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
