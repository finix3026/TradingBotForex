"""
Trading engine for XAUUSD AI trading bot
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
import math
from config import *
import MetaTrader5 as mt5
# Remove or update this line:
# from data.data_fetcher import data_fetcher
# If you need specific functions, import them directly, e.g.:
# from data.data_fetcher import fetch_historical_data, fetch_combined_historical_data
from models.ml_model import ml_model

logger = logging.getLogger(__name__)

class TradingEngine:
    def __init__(self):
        self.connected = False
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 3
        self.symbol_info = None
        self.daily_trades = 0
        self.daily_pnl = 0.0
        self.open_positions = []
        self.trade_history = []
        self.last_trade_time = None
        
        # Initialize connection once
        self.connect()
        self.load_symbol_info()

    def connect(self):
        """Connect to MT5 once"""
        if self.connected:
            return True
        try:
            if not mt5.initialize(
                login=int(MT5_LOGIN) if MT5_LOGIN else None,
                password=MT5_PASSWORD if MT5_PASSWORD else None,
                server=MT5_SERVER if MT5_SERVER else None,
                timeout=MT5_TIMEOUT
            ):
                logger.error(f"MT5 initialization failed: {mt5.last_error()}")
                return False
            
            if not mt5.symbol_select(SYMBOL, True):
                logger.error(f"Failed to select {SYMBOL}")
                return False
            
            self.connected = True
            logger.info(f"Successfully connected to MT5 for {SYMBOL}")
            self.reconnect_attempts = 0
            return True
        except Exception as e:
            logger.error(f"Connection error: {e}")
            return False

    def ensure_connection(self):
        """Check connection but avoid repeated init"""
        try:
            if self.connected:
                # Optional: quick check if MT5 is alive
                info = mt5.terminal_info()
                if info is not None:
                    return True
                # Mark disconnected if MT5 dead
                logger.warning("MT5 connection lost")
                self.connected = False
                try:
                    mt5.shutdown()
                except Exception:
                    pass
            
            # Attempt reconnect, but limit retries
            if self.reconnect_attempts >= self.max_reconnect_attempts:
                logger.error("Max reconnect attempts reached")
                return False
            
            self.reconnect_attempts += 1
            return self.connect()
        except Exception as e:
            logger.error(f"Error in ensure_connection: {e}")
            self.connected = False
            return False

    
    def is_market_open(self):
        """
        Check if the XAUUSD market is currently open for trading
        Returns True if market is open, False otherwise
        """
        try:
            # Ensure connection and symbol selection
            if not self.ensure_connection():
                return False
            
            # Method 1: Check symbol info for trading mode
            symbol_info = mt5.symbol_info(SYMBOL)
            if symbol_info is None:
                logger.error(f"Failed to get symbol info for {SYMBOL}")
                return False
            
            # Check if trading is allowed - be more lenient with trade modes
            if symbol_info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
                logger.info(f"Market is closed - Trade mode: {symbol_info.trade_mode} (DISABLED)")
                return False
            
            # Method 2: Try to get current tick
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                logger.info("Market is closed - No current tick available")
                return False
            
            # Method 3: Check if bid/ask prices are valid
            if tick.bid <= 0 or tick.ask <= 0:
                logger.info("Market is closed - Invalid bid/ask prices")
                return False
            
            # Method 4: Check spread (be more lenient with spread)
            spread = tick.ask - tick.bid
            if spread > 500:  # Increased from 100 to 500 (50 pips) - more lenient
                logger.info(f"Market might be closed - Very high spread: {spread}")
                return False
            
            # Method 5: Check if we can get recent price data
            current_price = self.get_current_price()
            if current_price is None:
                logger.info("Market is closed - Cannot get current price")
                return False
            
            logger.debug("Market is open and ready for trading")
            return True
            
        except Exception as e:
            logger.error(f"Error checking market status: {e}")
            return False
    
    def wait_for_market_open(self, max_retries=None):
        """
        Wait for market to open with retry logic
        Returns True if market opens, False if max retries exceeded
        """
        if max_retries is None:
            max_retries = self.max_market_check_retries
        
        retry_count = 0
        while retry_count < max_retries:
            if self.is_market_open():
                logger.info("Market is open - proceeding with trading")
                return True
            
            retry_count += 1
            logger.info(f"Market is closed - waiting {self.market_check_retry_interval} seconds before retry {retry_count}/{max_retries}")
            time.sleep(self.market_check_retry_interval)
        
        logger.warning(f"Market did not open after {max_retries} retries")
        return False
    
    def ensure_market_open_before_trade(self):
        """
        Ensure market is open before placing any trade
        Returns True if market is open, False otherwise
        """
        if self.is_market_open():
            return True
        
        logger.info("Market is closed - waiting for market to open...")
        return self.wait_for_market_open()
    
    def force_market_open_check(self):
        """
        Force market open check for debugging - bypasses strict checks
        Returns True if basic connectivity is available
        """
        try:
            if not self.ensure_connection():
                return False
            
            # Just check if we can get a tick
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                return False
            
            # Check if bid/ask prices are valid
            if tick.bid <= 0 or tick.ask <= 0:
                return False
            
            logger.info("Force market open check: PASSED")
            return True
            
        except Exception as e:
            logger.error(f"Error in force market open check: {e}")
            return False
    
    def load_symbol_info(self):
        """Load symbol information"""
        try:
            info = mt5.symbol_info(SYMBOL)
            if info is None:
                logger.error(f"Failed to get symbol info for {SYMBOL}")
                return False
            
            self.symbol_info = {
                'point': info.point,
                'digits': info.digits,
                'spread': info.spread,
                'trade_mode': info.trade_mode,
                'filling_mode': getattr(info, 'filling_mode', None),
                'trade_stops_level': getattr(info, 'trade_stops_level', 0),
                'trade_freeze_level': getattr(info, 'trade_freeze_level', 0),
                'volume_min': info.volume_min,
                'volume_max': info.volume_max,
                'volume_step': info.volume_step,
                'margin_initial': info.margin_initial,
                'margin_maintenance': info.margin_maintenance
            }

            # Derive pip size from symbol 'point' if available; fallback to config PIP_SIZE
            try:
                self.pip_size = float(info.point) if info.point else PIP_SIZE
            except Exception:
                self.pip_size = PIP_SIZE

            # Attempt to derive pip value from symbol metadata (tick value / contract size)
            self.pip_value = PIP_VALUE  # fallback
            try:
                # Try tick value and tick size
                tick_value = getattr(info, 'trade_tick_value', None) or getattr(info, 'tick_value', None)
                tick_size = getattr(info, 'trade_tick_size', None) or getattr(info, 'tick_size', None) or info.point
                if tick_value is not None and tick_size is not None:
                    # tick_value is value per tick_size; scale to pip_size
                    self.pip_value = float(tick_value) * (self.pip_size / float(tick_size))
                else:
                    # Try contract size if tick values are not available
                    contract_size = getattr(info, 'trade_contract_size', None) or getattr(info, 'contract_size', None) or getattr(info, 'lot_size', None)
                    if contract_size is not None:
                        # Approximate pip value = contract_size * pip_size (when quoted in USD)
                        self.pip_value = float(contract_size) * float(self.pip_size)
            except Exception as e:
                logger.warning(f"Could not derive pip value from symbol info; using fallback. Error: {e}")

            logger.info(f"Symbol info loaded: {self.symbol_info} (pip_size={self.pip_size}, pip_value={self.pip_value})")
            return True
            
        except Exception as e:
            logger.error(f"Error loading symbol info: {e}")
            return False

    def _get_order_filling_mode(self):
        """Return a supported MT5 order filling mode for the current symbol."""
        try:
            filling_mode = None
            if isinstance(self.symbol_info, dict):
                filling_mode = self.symbol_info.get('filling_mode')
            if filling_mode is None:
                info = mt5.symbol_info(SYMBOL)
                filling_mode = getattr(info, 'filling_mode', None) if info else None

            # filling_mode is typically a bitmask of SYMBOL_FILLING_* constants
            if filling_mode is None:
                return mt5.ORDER_FILLING_RETURN

            if filling_mode & getattr(mt5, 'SYMBOL_FILLING_IOC', 2):
                return mt5.ORDER_FILLING_IOC
            if filling_mode & getattr(mt5, 'SYMBOL_FILLING_FOK', 1):
                return mt5.ORDER_FILLING_FOK
            if filling_mode & getattr(mt5, 'SYMBOL_FILLING_RETURN', 4):
                return mt5.ORDER_FILLING_RETURN

            return mt5.ORDER_FILLING_RETURN
        except Exception:
            return mt5.ORDER_FILLING_RETURN

    def _safe_order_send(self, request, context):
        """Send order with defensive logging when MT5 returns None."""
        result = mt5.order_send(request)
        if result is None:
            logger.error(f"{context} order_send returned None: {mt5.last_error()}")
            logger.error(f"{context} request: {request}")
            return None
        return result

    def _round_volume_down_to_step(self, volume):
        """Round volume down to broker step and clamp to symbol limits."""
        try:
            v = float(volume)
            step = float(self.symbol_info.get('volume_step', 0.01)) if self.symbol_info else 0.01
            vmin = float(self.symbol_info.get('volume_min', 0.01)) if self.symbol_info else 0.01
            vmax = float(self.symbol_info.get('volume_max', 100.0)) if self.symbol_info else 100.0
            if step <= 0:
                step = 0.01
            # Floor to broker step
            v = math.floor(v / step + 1e-12) * step
            # Clamp to limits
            v = max(vmin, min(vmax, v))
            # Round using step precision
            decimals = max(0, len(str(step).split('.')[-1].rstrip('0')))
            return round(v, decimals)
        except Exception:
            return volume

    def _cap_volume_by_margin(self, order_type, volume, price, safety_ratio=0.98):
        """Cap requested volume to what free margin can support."""
        try:
            account = self.get_account_info()
            if not account or 'free_margin' not in account:
                return volume
            free_margin = float(account['free_margin'])
            if free_margin <= 0:
                return None
            # Initial margin estimate for requested volume
            margin_req = mt5.order_calc_margin(order_type, SYMBOL, float(volume), float(price))
            if margin_req is None or margin_req <= 0:
                return volume
            allowed_margin = free_margin * float(safety_ratio)
            if margin_req <= allowed_margin:
                return volume

            # Scale down proportionally and then iterate down by step until affordable.
            scaled = float(volume) * (allowed_margin / float(margin_req))
            adjusted = self._round_volume_down_to_step(scaled)
            vmin = float(self.symbol_info.get('volume_min', 0.01)) if self.symbol_info else 0.01
            step = float(self.symbol_info.get('volume_step', 0.01)) if self.symbol_info else 0.01
            while adjusted >= vmin:
                m = mt5.order_calc_margin(order_type, SYMBOL, float(adjusted), float(price))
                if m is not None and m <= allowed_margin:
                    logger.warning(
                        "Requested volume %.2f requires margin %.2f > allowed %.2f. Auto-capping to %.2f.",
                        float(volume), float(margin_req), float(allowed_margin), float(adjusted)
                    )
                    return adjusted
                adjusted = self._round_volume_down_to_step(float(adjusted) - step)
            return None
        except Exception as e:
            logger.warning(f"Margin-based volume cap skipped due to error: {e}")
            return volume

    def _cap_volume_by_sl_risk(self, order_type, volume, price, sl, safety_ratio=0.98):
        """Cap volume so projected loss at SL stays within configured risk budget."""
        try:
            if sl is None:
                return volume
            account = self.get_account_info()
            if not account or 'balance' not in account:
                return volume
            balance = float(account['balance'])
            if balance <= 0:
                return None

            # Use MT5 native P&L calc for 1.0 lot to avoid symbol pip-value mismatches.
            loss_per_lot = mt5.order_calc_profit(
                order_type, SYMBOL, 1.0, float(price), float(sl)
            )
            if loss_per_lot is None:
                return volume
            loss_per_lot = abs(float(loss_per_lot))
            if loss_per_lot <= 0:
                return volume

            max_loss_allowed = balance * float(RISK_PER_TRADE_PERCENT) * float(safety_ratio)
            req_loss = loss_per_lot * float(volume)
            if req_loss <= max_loss_allowed:
                return volume

            scaled = max_loss_allowed / loss_per_lot
            adjusted = self._round_volume_down_to_step(scaled)
            vmin = float(self.symbol_info.get('volume_min', 0.01)) if self.symbol_info else 0.01
            step = float(self.symbol_info.get('volume_step', 0.01)) if self.symbol_info else 0.01
            while adjusted >= vmin and (loss_per_lot * float(adjusted)) > max_loss_allowed:
                adjusted = self._round_volume_down_to_step(float(adjusted) - step)

            if adjusted < vmin:
                return None

            logger.warning(
                "Requested volume %.2f implies SL risk %.2f > allowed %.2f. Auto-capping to %.2f.",
                float(volume), float(req_loss), float(max_loss_allowed), float(adjusted)
            )
            return adjusted
        except Exception as e:
            logger.warning(f"SL-risk volume cap skipped due to error: {e}")
            return volume

    def get_pip_size(self):
        """Return pip size for the current symbol (price units per pip)."""
        try:
            if hasattr(self, 'pip_size') and self.pip_size is not None:
                return self.pip_size
            if self.symbol_info and 'point' in self.symbol_info:
                return float(self.symbol_info['point'])
            return PIP_SIZE
        except Exception:
            return PIP_SIZE

    def get_pip_value(self):
        """Return USD per pip per 1.0 lot for the symbol (fallback: config)."""
        try:
            if hasattr(self, 'pip_value') and self.pip_value is not None:
                return self.pip_value
            return PIP_VALUE
        except Exception:
            return PIP_VALUE

    def _get_min_stop_pips(self, current_price=None):
        """Compute minimum SL distance in pips based on spread + broker stop level + buffer."""
        try:
            pip = self.get_pip_size()
            point = None
            if self.symbol_info and 'point' in self.symbol_info:
                point = float(self.symbol_info['point'])
            if point is None or point <= 0:
                point = pip

            spread_pips = 0.0
            if current_price and 'ask' in current_price and 'bid' in current_price:
                spread_price = current_price['ask'] - current_price['bid']
                if spread_price is not None and spread_price > 0 and pip > 0:
                    spread_pips = spread_price / pip
            else:
                try:
                    spread_points = float(self.symbol_info.get('spread', 0))
                    if pip > 0:
                        spread_pips = (spread_points * point) / pip
                except Exception:
                    spread_pips = 0.0

            stop_level_pips = 0.0
            try:
                stop_level_points = float(self.symbol_info.get('trade_stops_level', 0))
                if pip > 0:
                    stop_level_pips = (stop_level_points * point) / pip
            except Exception:
                stop_level_pips = 0.0

            return max(0.0, spread_pips + stop_level_pips + STOP_LEVEL_BUFFER_PIPS)
        except Exception:
            return STOP_LEVEL_BUFFER_PIPS
    
    def get_recent_swing(self, direction, lookback=5):
        """Get recent swing low (BUY) or swing high (SELL) for structural SL placement.
        
        Returns the minimum low for BUY direction or maximum high for SELL direction
        from the recent `lookback` M15 candles.
        """
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 1, lookback)
        if rates is None or len(rates) < lookback:
            return None
        if direction == 'BUY':
            return min(r['low'] for r in rates)
        else:
            return max(r['high'] for r in rates)
    
    def get_account_info(self):
        """Get account information"""
        try:
            # Ensure connection is active before getting account info
            if not self.ensure_connection():
                logger.error("Failed to ensure connection for account info")
                return None
            
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("MT5 account_info() returned None")
                return None
            
            return {
                'balance': account_info.balance,
                'equity': account_info.equity,
                'margin': account_info.margin,
                'free_margin': account_info.margin_free,
                'profit': account_info.profit,
                'currency': account_info.currency
            }
            
        except Exception as e:
            logger.error(f"Error getting account info: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return None
    
    def calculate_position_size(self, risk_percentage=0.02):
        """Always use fixed LOT_SIZE from config.py"""
        try:
            logger.info(f"Using fixed lot size from config: {LOT_SIZE}")
            return LOT_SIZE
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return LOT_SIZE

    def check_daily_loss_limit(self):
        """Check if daily loss exceeds 4% of account balance. Resets every day."""
        try:
            # Reset daily P&L if it's a new day
            current_time = datetime.now()
            if self.last_trade_time is None or current_time.date() != self.last_trade_time.date():
                self.daily_pnl = 0.0
                logger.info("Daily P&L reset - new day")
            account_info = self.get_account_info()
            if account_info is None:
                logger.warning("Could not get account info for daily loss check. Allowing trading.")
                return True
            daily_loss = max(0, -self.daily_pnl)
            # Use configured percent for daily loss limit
            loss_limit = MAX_DAILY_LOSS_PERCENT * account_info['balance']
            logger.info(f"Daily loss check: daily_pnl=${self.daily_pnl:.2f}, loss_limit=${loss_limit:.2f}")
            if daily_loss >= loss_limit:
                logger.warning(f"Daily loss limit reached: {daily_loss:.2f} >= {loss_limit:.2f}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error checking daily loss limit: {e}")
            return True  # Allow trading if check fails

    def get_current_price(self):
        """Get current bid/ask prices"""
        try:
            if not self.ensure_connection():
                return None
            
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                logger.error("Failed to get current price")
                return None
            
            return {
                'bid': tick.bid,
                'ask': tick.ask,
                'last': tick.last,
                'volume': tick.volume,
                'time': tick.time
            }
            
        except Exception as e:
            logger.error(f"Error getting current price: {e}")
            return None
    
    def place_order(self, order_type, volume, price=None, sl=None, tp=None, comment=""):
        """Place a market order with market open check"""
        try:
            # Check if market is open before placing order
            if not self.ensure_market_open_before_trade():
                logger.error("Cannot place order - market is closed")
                return None
            
            # Ensure connection is active
            if not self.ensure_connection():
                logger.error("Cannot place order - connection failed")
                return None
            
            # Get current price if not provided
            if price is None:
                current_price = self.get_current_price()
                if current_price is None:
                    return None
                
                if order_type == mt5.ORDER_TYPE_BUY:
                    price = current_price['ask']
                else:
                    price = current_price['bid']

            # Ensure requested volume is broker-normalized and affordable by margin.
            volume = self._round_volume_down_to_step(volume)
            try:
                hard_cap = float(MAX_ORDER_LOT)
                if hard_cap > 0 and float(volume) > hard_cap:
                    logger.warning(
                        "Requested volume %.2f exceeds MAX_ORDER_LOT %.2f. Capping.",
                        float(volume), hard_cap
                    )
                    volume = self._round_volume_down_to_step(hard_cap)
            except Exception:
                pass
            volume = self._cap_volume_by_sl_risk(order_type, volume, price, sl)
            if volume is None:
                logger.error("Cannot place order - SL-based risk cap rejects minimum lot.")
                return None
            volume = self._cap_volume_by_margin(order_type, volume, price)
            if volume is None:
                logger.error("Cannot place order - insufficient free margin for minimum lot.")
                return None
            try:
                if sl is not None:
                    projected = mt5.order_calc_profit(order_type, SYMBOL, float(volume), float(price), float(sl))
                    if projected is not None:
                        logger.info("Projected SL loss at send volume %.2f: %.2f", float(volume), float(projected))
            except Exception:
                pass
             
            # Prepare order request - delay SL/TP to avoid same-candle SL hits
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": volume,
                "type": order_type,
                "price": price,
                "deviation": MAX_SLIPPAGE,
                "magic": 234000,
                "comment": f"AI_XAUUSD_{comment}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._get_order_filling_mode(),
            }
            # Only include SL/TP keys if values are provided; some brokers reject None.
            if sl is not None:
                request["sl"] = sl
            if tp is not None:
                request["tp"] = tp
            
            # Send order
            logger.info(f"Sending order: {request}")
            result = self._safe_order_send(request, "Place")
            if result is None:
                return None
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Order failed: {result.retcode} - {result.comment}")
                logger.error(f"Order details: {result}")
                return None
            
            # Allow spread + noise to settle before setting SL/TP
            if sl is not None or tp is not None:
                time.sleep(15)
                self.modify_position_sl_tp(result.order, sl, tp)
            
            # Update daily counters
            self.daily_trades += 1
            self.last_trade_time = datetime.now()
            
            # Log successful order
            order_info = {
                'ticket': result.order,
                'volume': volume,
                'price': price,
                'type': 'BUY' if order_type == mt5.ORDER_TYPE_BUY else 'SELL',
                'sl': sl,
                'tp': tp,
                'time': datetime.now(),
                'comment': comment
            }
            
            logger.info(f"Order placed successfully: {order_info}")
            self.trade_history.append(order_info)
            
            return result
            
        except Exception as e:
            logger.error(f"Error placing order: {e}")
            return None
    
    def get_atr(self, period=14):
        """Calculate ATR (Average True Range) and return it in pips.

        Returns ATR expressed as pips (1 price unit / PIP_SIZE pips).
        """
        try:
            # Use M15 timeframe for ATR to match trading timeframe
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, period + 1)
            if rates is None or len(rates) < period + 1:
                return 10  # fallback ATR in pips
            high = [r['high'] for r in rates]
            low = [r['low'] for r in rates]
            close = [r['close'] for r in rates]
            trs = [max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1])) for i in range(1, len(rates))]
            atr_price_units = np.mean(trs)
            # Optional smoothing
            try:
                if ATR_SMOOTH:
                    trs_series = pd.Series(trs)
                    if ATR_SMOOTH_METHOD == 'ema':
                        atr_price_units = trs_series.ewm(span=ATR_SMOOTH_PERIOD, adjust=False).mean().iloc[-1]
                    elif ATR_SMOOTH_METHOD == 'median':
                        period = min(len(trs), ATR_SMOOTH_PERIOD)
                        atr_price_units = trs_series.rolling(window=period, min_periods=1).median().iloc[-1]
                    else:
                        atr_price_units = np.mean(trs)
            except Exception:
                atr_price_units = np.mean(trs)
            # Convert price-unit ATR to pips using derived pip size, with safe fallback
            try:
                pip = self.get_pip_size()
                if pip is None or pip == 0:
                    pip = PIP_SIZE
                atr_pips = atr_price_units / pip
            except Exception:
                atr_pips = FALLBACK_ATR_PIPS
            return atr_pips
        except Exception as e:
            logger.error(f"Error calculating ATR: {e}")
            return 10

    def calculate_dynamic_risk(self, confidence, lot_size_factor=1.0, min_sl_pips_override=None):
        """Determine lot size and dynamic SL/TP.

        Priority sizing method:
        1) If account balance is available, use RISK_PER_TRADE_PERCENT and PIP_VALUE to compute lot size from risk per trade and SL.
        2) Fallback to confidence-based sizing if account info is unavailable.
        """
        def _clamp01(x):
            try:
                return max(0.0, min(1.0, float(x)))
            except Exception:
                return 0.0

        def _lerp(a, b, t):
            return float(a) + (float(b) - float(a)) * float(t)

        def _confidence_norm(conf):
            try:
                denom = max(1e-9, 1.0 - float(PREDICTION_THRESHOLD))
                return _clamp01((float(conf) - float(PREDICTION_THRESHOLD)) / denom)
            except Exception:
                return 0.0

        atr = self.get_atr()
        # Cap SL pips between STOP_LOSS_PIPS and MAX_SL_PIPS to avoid oversized SLs
        # Enforce dynamic minimum SL for XAUUSD volatility
        base_sl_pips = float(min(max(atr, STOP_LOSS_PIPS), MAX_SL_PIPS))
        dynamic_min_sl = max(MIN_SL_BASE_PIPS, atr * MIN_SL_ATR_MULT)
        sl_pips = max(base_sl_pips, dynamic_min_sl)

        # Confidence-adaptive SL/TP shaping.
        tp_rr = 2.5
        if CONFIDENCE_ADAPTIVE_TP_SL:
            cn = _confidence_norm(confidence)
            sl_mult = _lerp(CONFIDENCE_SL_MIN_MULT, CONFIDENCE_SL_MAX_MULT, cn)
            tp_rr = _lerp(CONFIDENCE_TP_RR_MIN, CONFIDENCE_TP_RR_MAX, cn)
            sl_pips = sl_pips * sl_mult
            # Re-apply hard bounds and market safety floors after scaling.
            sl_pips = float(min(max(sl_pips, dynamic_min_sl), MAX_SL_PIPS))
        if min_sl_pips_override is not None:
            try:
                sl_pips = max(sl_pips, float(min_sl_pips_override))
            except Exception:
                pass
        tp_pips = sl_pips * tp_rr

        try:
            account_info = self.get_account_info()
            pip_value = self.get_pip_value()
            if account_info and 'balance' in account_info:
                risk_amount = account_info['balance'] * RISK_PER_TRADE_PERCENT
                # Avoid division by zero
                if sl_pips <= 0 or pip_value <= 0:
                    raise ValueError("Invalid SL or pip value for sizing")
                raw_lots = risk_amount / (sl_pips * pip_value)
                # Apply factors and rounding
                lot_size = round(max(self.symbol_info['volume_min'], min(self.symbol_info['volume_max'], raw_lots * float(lot_size_factor))), 2)
            else:
                # Fallback: confidence-based sizing
                lot_size = max(self.symbol_info['volume_min'], min(self.symbol_info['volume_max'], round(confidence * lot_size_factor, 2)))
        except Exception as e:
            logger.warning(f"Dynamic risk calculation fallback due to error: {e}")
            lot_size = max(self.symbol_info['volume_min'], min(self.symbol_info['volume_max'], round(confidence * lot_size_factor, 2)))

        return lot_size, sl_pips, tp_pips

    def _adjust_volume_for_actual_sl(self, volume, planned_sl_pips, actual_sl_pips):
        """Scale volume so actual stop distance keeps intended dollar risk per trade."""
        try:
            planned = float(planned_sl_pips)
            actual = float(actual_sl_pips)
            if planned <= 0 or actual <= 0:
                return volume
            adjusted = float(volume) * (planned / actual)
            volume_min = float(self.symbol_info['volume_min'])
            volume_max = float(self.symbol_info['volume_max'])
            if adjusted < volume_min:
                return None
            adjusted = max(volume_min, min(volume_max, adjusted))
            return round(adjusted, 2)
        except Exception:
            return volume

    def get_recent_atr_percentile(self, period=50, percentile=90, atr_period=14):
        """Return the ATR percentile for volatility filter.

        Efficient implementation: fetch recent candles once and compute an ATR series
        (in pips) rather than calling get_atr() repeatedly (which refetches data).
        """
        try:
            # Local import to avoid circular top-level imports and keep function self-contained
            from data.data_fetcher import fetch_recent_candles

            # Fetch sufficient recent candles to compute an ATR series
            count = max(period + atr_period + 20, 200)
            df = fetch_recent_candles(count=count)
            if df is None or df.empty or len(df) < atr_period + period:
                return None

            # Compute true ranges (price units) from the candle series
            highs = df['high'].values
            lows = df['low'].values
            closes = df['close'].values
            trs = []
            for i in range(1, len(df)):
                tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
                trs.append(tr)
            trs_series = pd.Series(trs)

            # Smooth TR into an ATR series according to ATR_SMOOTH settings
            if ATR_SMOOTH:
                if ATR_SMOOTH_METHOD == 'ema':
                    atr_price_series = trs_series.ewm(span=ATR_SMOOTH_PERIOD, adjust=False).mean()
                elif ATR_SMOOTH_METHOD == 'median':
                    atr_price_series = trs_series.rolling(window=ATR_SMOOTH_PERIOD, min_periods=1).median()
                else:
                    atr_price_series = trs_series.rolling(window=ATR_SMOOTH_PERIOD, min_periods=1).mean()
            else:
                atr_price_series = trs_series.rolling(window=atr_period, min_periods=1).mean()

            # Convert price-unit ATR series to pips
            pip = self.get_pip_size()
            if pip is None or pip == 0:
                pip = PIP_SIZE
            atr_pips_series = (atr_price_series / pip).dropna().values

            if len(atr_pips_series) < period:
                return None

            recent = atr_pips_series[-period:]
            recent_clipped = np.clip(recent, None, MAX_SL_PIPS)
            return np.percentile(recent_clipped, percentile)
        except Exception as e:
            logger.warning(f"Failed to compute ATR percentile efficiently: {e}")
            # Fallback to original (less efficient) method
            atrs = []
            for i in range(period):
                atr = self.get_atr()
                atrs.append(atr)
            if len(atrs) < period:
                return None
            atrs_clipped = np.clip(atrs, None, MAX_SL_PIPS)
            return np.percentile(atrs_clipped, percentile)

    def _atr_pips_to_price(self, atr_pips):
        """Convert ATR from pips to price units for readable logs."""
        try:
            return float(atr_pips) * float(self.get_pip_size())
        except Exception:
            return float(atr_pips)

    def get_drawdown(self):
        """Return current drawdown as a fraction of peak equity."""
        account_info = self.get_account_info()
        if not hasattr(self, 'peak_equity'):
            self.peak_equity = account_info['balance'] if account_info else 0
        if account_info and account_info['equity'] > self.peak_equity:
            self.peak_equity = account_info['equity']
        if account_info and self.peak_equity > 0:
            return (self.peak_equity - account_info['equity']) / self.peak_equity
        return 0

    def close_opposite_positions(self, direction):
        """Close all open positions in the opposite direction before opening a new one."""
        positions = self.get_open_positions()
        # mt5 is already imported globally
        for pos in positions:
            if direction == 'BUY' and pos.type == mt5.POSITION_TYPE_SELL:
                self.close_position(pos.ticket)
            elif direction == 'SELL' and pos.type == mt5.POSITION_TYPE_BUY:
                self.close_position(pos.ticket)

    def open_buy_position(self, confidence, comment="BUY", last_trade_was_loss=False, lot_size_factor_override=None):
        """Open a buy position using confidence as lot size, dynamic SL/TP, and no hedging. Applies volatility and drawdown filters.
        Optional `lot_size_factor_override` multiplies the computed lot size factor (useful for reduced-risk fallbacks).
        """
        try:
            logger.info(f"Opening BUY position with confidence: {confidence}")
            if not self.check_daily_loss_limit():
                logger.error("Daily loss limit reached, skipping trade.")
                return None
            # Volatility filter
            atr = self.get_atr()
            atr_percentile = self.get_recent_atr_percentile()
            atr_clipped = min(atr, MAX_SL_PIPS)
            if atr_percentile is not None:
                threshold = max(atr_percentile * VOLATILITY_FILTER_MULTIPLIER, STOP_LOSS_PIPS)
                if atr_clipped > threshold:
                    logger.info(
                        "ATR %.2f pips (%.2f price units, clipped %.2f pips) exceeds volatility threshold %.2f pips "
                        "(90th percentile=%.2f pips), skipping trade.",
                        atr,
                        self._atr_pips_to_price(atr),
                        atr_clipped,
                        threshold,
                        atr_percentile
                    )
                    return None
            # Drawdown-based risk tuning (adjust lot size, but DO NOT block on confidence here — main handles confidence)
            drawdown = self.get_drawdown()
            lot_size_factor = 1.0
            if drawdown > 0.07:
                lot_size_factor = 0.5
                logger.info(f"Drawdown {drawdown:.2%} > 7% - reducing lot size factor to {lot_size_factor}")
            # Reduce lot size after a recent loss
            if last_trade_was_loss:
                lot_size_factor *= 0.5
                logger.info("Last trade was a loss - reducing lot size factor by 50%")
            # Apply override multiplier (e.g., fallback smaller lots)
            if lot_size_factor_override is not None:
                lot_size_factor *= float(lot_size_factor_override)
            self.close_opposite_positions('BUY')
            current_price = self.get_current_price()
            if current_price is None:
                logger.error("Failed to get current price")
                return None
            open_price = current_price['ask']
            min_stop_pips = self._get_min_stop_pips(current_price)
            volume, sl_pips, tp_pips = self.calculate_dynamic_risk(
                confidence,
                lot_size_factor,
                min_sl_pips_override=min_stop_pips
            )
            # sl_pips and tp_pips are in pips; convert to price units before applying
            # Use swing-based SL to avoid same-candle SL hits
            swing_low = self.get_recent_swing('BUY')
            atr_sl = open_price - (sl_pips * self.get_pip_size())
            if swing_low:
                sl = min(
                    atr_sl,
                    swing_low - (CANDLE_BUFFER_PIPS * self.get_pip_size())
                )
            else:
                sl = atr_sl
            actual_sl_pips = abs(open_price - sl) / self.get_pip_size()
            adjusted_volume = self._adjust_volume_for_actual_sl(volume, sl_pips, actual_sl_pips)
            if adjusted_volume is None:
                logger.info(
                    f"Skipping BUY: actual SL {actual_sl_pips:.2f} pips requires volume below minimum."
                )
                return None
            volume = adjusted_volume
            tp = open_price + (tp_pips * self.get_pip_size())
            logger.info(f"Placing BUY: volume={volume}, sl={sl}, tp={tp}")
            result = self.place_order(
                order_type=mt5.ORDER_TYPE_BUY,
                volume=volume,
                price=open_price,
                sl=sl,
                tp=tp,
                comment=comment
            )
            return result
        except Exception as e:
            logger.error(f"Error opening buy position: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return None

    def open_sell_position(self, confidence, comment="SELL", last_trade_was_loss=False, lot_size_factor_override=None):
        """Open a sell position using confidence as lot size, dynamic SL/TP, and no hedging. Applies volatility and drawdown filters.
        Optional `lot_size_factor_override` multiplies the computed lot size factor (useful for reduced-risk fallbacks).
        """
        try:
            logger.info(f"Opening SELL position with confidence: {confidence}")
            if not self.check_daily_loss_limit():
                logger.error("Daily loss limit reached, skipping trade.")
                return None
            # Volatility filter
            atr = self.get_atr()
            atr_percentile = self.get_recent_atr_percentile()
            atr_clipped = min(atr, MAX_SL_PIPS)
            if atr_percentile is not None:
                threshold = max(atr_percentile * VOLATILITY_FILTER_MULTIPLIER, STOP_LOSS_PIPS)
                if atr_clipped > threshold:
                    logger.info(
                        "ATR %.2f pips (%.2f price units, clipped %.2f pips) exceeds volatility threshold %.2f pips "
                        "(90th percentile=%.2f pips), skipping trade.",
                        atr,
                        self._atr_pips_to_price(atr),
                        atr_clipped,
                        threshold,
                        atr_percentile
                    )
                    return None
            # Drawdown-based risk tuning (adjust lot size, but DO NOT block on confidence here — main handles confidence)
            drawdown = self.get_drawdown()
            lot_size_factor = 1.0
            if drawdown > 0.07:
                lot_size_factor = 0.5
                logger.info(f"Drawdown {drawdown:.2%} > 7% - reducing lot size factor to {lot_size_factor}")
            # Reduce lot size after a recent loss
            if last_trade_was_loss:
                lot_size_factor *= 0.5
                logger.info("Last trade was a loss - reducing lot size factor by 50%")
            # Apply override multiplier (e.g., fallback smaller lots)
            if lot_size_factor_override is not None:
                lot_size_factor *= float(lot_size_factor_override)
            self.close_opposite_positions('SELL')
            current_price = self.get_current_price()
            if current_price is None:
                logger.error("Failed to get current price")
                return None
            open_price = current_price['bid']
            min_stop_pips = self._get_min_stop_pips(current_price)
            volume, sl_pips, tp_pips = self.calculate_dynamic_risk(
                confidence,
                lot_size_factor,
                min_sl_pips_override=min_stop_pips
            )
            # Convert pips to price units
            # Use swing-based SL to avoid same-candle SL hits
            swing_high = self.get_recent_swing('SELL')
            atr_sl = open_price + (sl_pips * self.get_pip_size())
            if swing_high:
                sl = max(
                    atr_sl,
                    swing_high + (CANDLE_BUFFER_PIPS * self.get_pip_size())
                )
            else:
                sl = atr_sl
            actual_sl_pips = abs(open_price - sl) / self.get_pip_size()
            adjusted_volume = self._adjust_volume_for_actual_sl(volume, sl_pips, actual_sl_pips)
            if adjusted_volume is None:
                logger.info(
                    f"Skipping SELL: actual SL {actual_sl_pips:.2f} pips requires volume below minimum."
                )
                return None
            volume = adjusted_volume
            tp = open_price - (tp_pips * self.get_pip_size())
            logger.info(f"Placing SELL: volume={volume}, sl={sl}, tp={tp}")
            result = self.place_order(
                order_type=mt5.ORDER_TYPE_SELL,
                volume=volume,
                price=open_price,
                sl=sl,
                tp=tp,
                comment=comment
            )
            return result
        except Exception as e:
            logger.error(f"Error opening sell position: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return None

    def update_trailing_stops(self):
        """Update trailing stops for all open positions using config-based trailing rules."""
        try:
            def _position_age_seconds(position):
                """Return position age in seconds from MT5 position fields."""
                try:
                    now_ts = datetime.now().timestamp()
                    t_msc = getattr(position, 'time_msc', None)
                    if t_msc is not None and float(t_msc) > 0:
                        return max(0.0, now_ts - (float(t_msc) / 1000.0))
                    t = getattr(position, 'time', None)
                    if isinstance(t, datetime):
                        open_ts = t.timestamp()
                    elif t is not None:
                        open_ts = float(t)
                        # Defensive: if broker exposes milliseconds in `time`
                        if open_ts > 1e11:
                            open_ts = open_ts / 1000.0
                    else:
                        return None
                    return max(0.0, now_ts - open_ts)
                except Exception:
                    return None

            positions = self.get_open_positions()
            for pos in positions:
                if pos.symbol != SYMBOL:
                    continue
                current_price = self.get_current_price()
                if current_price is None:
                    continue
                pip = self.get_pip_size()
                trailing_start = max(float(TRAILING_START_PIPS), 1.0)
                trailing_stop = max(float(TRAILING_STOP_PIPS), 1.0)
                min_trade_age_seconds = max(float(TRAILING_MIN_TRADE_AGE_SECONDS), 0.0)
                min_step_pips = max(float(TRAILING_MIN_STEP_PIPS), 0.0)
                age_seconds = _position_age_seconds(pos)
                if age_seconds is not None and age_seconds < min_trade_age_seconds:
                    continue
                if pos.type == mt5.POSITION_TYPE_BUY:
                    # Compute profit in pips
                    price_move = current_price['bid'] - pos.price_open
                    profit_pips = price_move / pip
                    if profit_pips >= trailing_start:
                        new_sl = current_price['bid'] - (trailing_stop * pip)
                        # Prevent trailing SL from crossing entry too early
                        if new_sl <= pos.price_open:
                            continue
                        current_sl = float(pos.sl) if pos.sl is not None else 0.0
                        if new_sl > current_sl:
                            if current_sl > 0.0 and pip > 0:
                                step_pips = (new_sl - current_sl) / pip
                                if step_pips < min_step_pips:
                                    continue
                            logger.info(f"Updating trailing SL for BUY position {pos.ticket}: {pos.sl} -> {new_sl}")
                            self.modify_position_sl(pos.ticket, new_sl)
                elif pos.type == mt5.POSITION_TYPE_SELL:
                    price_move = pos.price_open - current_price['ask']
                    profit_pips = price_move / pip
                    if profit_pips >= trailing_start:
                        new_sl = current_price['ask'] + (trailing_stop * pip)
                        # Prevent trailing SL from crossing entry too early
                        if new_sl >= pos.price_open:
                            continue
                        current_sl = float(pos.sl) if pos.sl is not None else 0.0
                        if new_sl < current_sl or current_sl == 0.0:
                            if current_sl > 0.0 and pip > 0:
                                step_pips = (current_sl - new_sl) / pip
                                if step_pips < min_step_pips:
                                    continue
                            logger.info(f"Updating trailing SL for SELL position {pos.ticket}: {pos.sl} -> {new_sl}")
                            self.modify_position_sl(pos.ticket, new_sl)
        except Exception as e:
            logger.error(f"Error updating trailing stops: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")

    def modify_position_sl(self, ticket, new_sl):
        """Modify the stop loss of an open position."""
        try:
            if not self.ensure_connection():
                logger.error("Cannot modify SL - connection failed")
                return False
            # mt5 is already imported globally
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"Position {ticket} not found for SL modification.")
                return False
            position = position[0]
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": ticket,
                "symbol": position.symbol,
                "sl": new_sl,
                "tp": position.tp,
                "magic": 234000,
                "comment": "TRAILING_SL_UPDATE",
            }
            result = self._safe_order_send(request, "Modify SL")
            if result is None:
                return False
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Failed to modify SL for position {ticket}: {result.retcode} - {result.comment}")
                return False
            logger.info(f"Trailing SL updated for position {ticket}: {new_sl}")
            return True
        except Exception as e:
            logger.error(f"Error modifying SL for position {ticket}: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    def modify_position_sl_tp(self, ticket, sl, tp):
        """Modify both stop loss and take profit for an open position.
        
        Used after initial order placement to set SL/TP after spread/noise settles.
        """
        try:
            if not self.ensure_connection():
                logger.error("Cannot modify SL/TP - connection failed")
                return False
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"Position {ticket} not found for SL/TP modification.")
                return False
            position = position[0]
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": ticket,
                "symbol": position.symbol,
                "sl": sl,
                "tp": tp,
                "magic": 234000,
                "comment": "INITIAL_SLTP_SET",
            }
            result = self._safe_order_send(request, "Modify SL/TP")
            if result is None:
                return False
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Failed to modify SL/TP for position {ticket}: {result.retcode} - {result.comment}")
                return False
            logger.info(f"SL/TP set for position {ticket}: sl={sl}, tp={tp}")
            return True
        except Exception as e:
            logger.error(f"Error modifying SL/TP for position {ticket}: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    def get_open_positions(self):
        """Get all open positions"""
        try:
            positions = mt5.positions_get(symbol=SYMBOL)
            if positions is None:
                return []
            
            return positions
            
        except Exception as e:
            logger.error(f"Error getting open positions: {e}")
            return []
    
    def close_position(self, ticket):
        """Close a specific position with market open check"""
        try:
            # Check if market is open before closing position
            if not self.ensure_market_open_before_trade():
                logger.error("Cannot close position - market is closed")
                return None
            if not self.ensure_connection():
                logger.error("Cannot close position - connection failed")
                return None
            
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"Position {ticket} not found")
                return None
            
            position = position[0]
            
            # Determine order type for closing
            if position.type == mt5.POSITION_TYPE_BUY:
                close_type = mt5.ORDER_TYPE_SELL
                price = self.get_current_price()['bid']
            else:
                close_type = mt5.ORDER_TYPE_BUY
                price = self.get_current_price()['ask']
            
            # Prepare close request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": position.volume,
                "type": close_type,
                "position": ticket,
                "price": price,
                "deviation": MAX_SLIPPAGE,
                "magic": 234000,
                "comment": "AI_XAUUSD_CLOSE",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._get_order_filling_mode(),
            }
            
            # Send close order
            result = self._safe_order_send(request, "Close")
            if result is None:
                return None
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Close order failed: {result.retcode} - {result.comment}")
                return None
            
            logger.info(f"Position {ticket} closed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Error closing position {ticket}: {e}")
            return None
    
    def close_all_positions(self):
        """Close all open positions"""
        try:
            positions = self.get_open_positions()
            closed_count = 0
            
            for position in positions:
                result = self.close_position(position.ticket)
                if result:
                    closed_count += 1
            
            logger.info(f"Closed {closed_count} positions")
            return closed_count
            
        except Exception as e:
            logger.error(f"Error closing all positions: {e}")
            return 0
    
    def get_trade_history(self, start_date=None, end_date=None):
        """Get trade history

        Returns a normalized list of dicts for each deal with consistent keys
        (e.g. 'profit' and 'pnl') so callers in `main.py` and tests can use
        simple dict access rather than MT5-specific deal objects.
        """
        try:
            if start_date is None:
                start_date = datetime.now() - timedelta(days=30)
            if end_date is None:
                end_date = datetime.now()
            
            # Use Python datetime objects directly
            start_dt = start_date
            end_dt = end_date
            
            # Get deals
            deals = mt5.history_deals_get(start_dt, end_dt)
            if deals is None:
                return []
            
            # Filter for our symbol
            symbol_deals = [deal for deal in deals if getattr(deal, 'symbol', None) == SYMBOL]

            normalized = []
            for deal in symbol_deals:
                normalized.append({
                    'ticket': getattr(deal, 'ticket', None),
                    'symbol': getattr(deal, 'symbol', None),
                    'volume': getattr(deal, 'volume', None),
                    'profit': float(getattr(deal, 'profit', 0.0)),
                    'pnl': float(getattr(deal, 'profit', 0.0)),
                    'time': datetime.fromtimestamp(getattr(deal, 'time', None)) if getattr(deal, 'time', None) else None,
                    'type': getattr(deal, 'type', None),
                    'order': getattr(deal, 'order', None),
                })

            return normalized
            
        except Exception as e:
            logger.error(f"Error getting trade history: {e}")
            return []
    
    def update_daily_pnl(self):
        """Update daily P&L from closed trades"""
        try:
            # Get today's closed trades
            today = datetime.now().date()
            start_date = datetime.combine(today, datetime.min.time())
            end_date = datetime.combine(today, datetime.max.time())
            
            deals = self.get_trade_history(start_date, end_date)
            
            # Calculate P&L from normalized deal dicts
            daily_pnl = sum(deal['profit'] for deal in deals)
            self.daily_pnl = daily_pnl
            
            logger.info(f"Daily P&L updated: {daily_pnl:.2f}")
            
        except Exception as e:
            logger.error(f"Error updating daily P&L: {e}")
    
    def disconnect(self):
        """Disconnect from MT5"""
        mt5.shutdown()
        self.connected = False
        logger.info("Disconnected from MT5")

# Global instance
trading_engine = TradingEngine() 
