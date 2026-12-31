/* Semantic colour tones. One mapping per meaning, used everywhere. */
import { isNum } from './format'

/** Direction of a signed number -> 'up' | 'down' | 'flat'. */
export const dirTone = value => (isNum(value) && value > 0 ? 'up' : isNum(value) && value < 0 ? 'down' : 'flat')

/** Signal strength with a dead band -> 'bull' | 'bear' | 'neutral'. */
export const signalTone = (value, band = 0.1) =>
  isNum(value) && value > band ? 'bull' : isNum(value) && value < -band ? 'bear' : 'neutral'

/** M1 / rule action -> 'bull' | 'bear' | 'neutral'. */
export const actionTone = action => (action === 'BUY' ? 'bull' : action === 'SELL' ? 'bear' : 'neutral')
