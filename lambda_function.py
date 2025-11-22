import pandas as pd
from datetime import datetime, timedelta
import json
import boto3
from botocore.exceptions import ClientError
from boto3.dynamodb.conditions import Key
import io
import decimal
import logging

# Configure logging for clear output in AWS CloudWatch
logger = logging.getLogger()
logger.setLevel(logging.INFO)
# Initialize AWS clients globally for better performance in Lambda
s3_client = boto3.client('s3')
dynamodb = boto3.resource('dynamodb')
# Indicator Calculation and Signal Generation Functions 
def calculate_sma(data, length):
    return data['close'].rolling(window=length).mean()

def calculate_rsi(data, length=14):
    delta = data['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=length).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=length).mean()
    rs = gain / loss
    rs[loss == 0] = 100
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_bollinger_bands(data, length=20, std_dev_multiplier=2):
    bbm = data['close'].rolling(window=length).mean()
    std_dev = data['close'].rolling(window=length).std()
    bbu = bbm + (std_dev * std_dev_multiplier)
    bbl = bbm - (std_dev * std_dev_multiplier)
    return bbm, bbu, bbl

def calculate_obv(data):
    obv = (data['volume'] * (~data['close'].diff().le(0) * 2 - 1)).cumsum()
    return obv

def calculate_macd(data, fast=12, slow=26, signal=9):
    ema_fast = data['close'].ewm(span=fast, adjust=False).mean()
    ema_slow = data['close'].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def get_trend_signal(latest_data):
    signal = {"trend_status": "Sideways", "crossover_event": "None"}
    if latest_data['SMA_50'] > latest_data['SMA_200'] and latest_data['prev_SMA_50'] <= latest_data['prev_SMA_200']:
        signal['crossover_event'] = "Golden Cross"; signal['trend_status'] = "Strong Uptrend"
    elif latest_data['SMA_50'] < latest_data['SMA_200'] and latest_data['prev_SMA_50'] >= latest_data['prev_SMA_200']:
        signal['crossover_event'] = "Death Cross"; signal['trend_status'] = "Downtrend"
    elif latest_data['close'] > latest_data['SMA_50']:
        signal['trend_status'] = "Uptrend"
    elif latest_data['close'] < latest_data['SMA_50']:
        signal['trend_status'] = "Downtrend"
    return signal

def get_momentum_signal(latest_data):
    rsi_value = latest_data['RSI_14']
    if rsi_value > 70: return "Overbought"
    if rsi_value < 30: return "Oversold"
    return "Neutral"

def get_volatility_signal(latest_data):
    if pd.notna(latest_data['Bandwidth']) and pd.notna(latest_data['min_bandwidth_6m']) and latest_data['Bandwidth'] <= latest_data['min_bandwidth_6m']:
        return "Volatility Squeeze Detected"
    return "Normal Volatility"

def get_volume_signal(latest_data):
    price_trending_up = latest_data['close'] > latest_data['SMA_20']
    volume_trending_up = latest_data['OBV'] > latest_data['OBV_SMA_20']
    if price_trending_up and volume_trending_up: return "Uptrend Confirmed by Volume"
    if not price_trending_up and not volume_trending_up: return "Downtrend Confirmed by Volume"
    return "Volume Divergence Warning"

def get_macd_signal(latest_data):
    if latest_data['MACD'] > latest_data['MACD_Signal']: return "Bullish"
    else: return "Bearish"

# Data Handling Functions
def fetch_stock_list(table):
    logger.info(f"Fetching stock list from DynamoDB table '{table.name}'...")
    stock_list = []
    response = table.scan(ProjectionExpression="stock_symbol")
    stock_list.extend([item['stock_symbol'] for item in response.get('Items', [])])
    while 'LastEvaluatedKey' in response:
        response = table.scan(ExclusiveStartKey=response['LastEvaluatedKey'], ProjectionExpression="stock_symbol")
        stock_list.extend([item['stock_symbol'] for item in response.get('Items', [])])
    logger.info(f"Successfully fetched {len(stock_list)} stocks.")
    return stock_list

def load_s3_data(bucket, key):
    logger.info(f"Loading historical data from S3: s3://{bucket}/{key}")
    try:
        s3_object = s3_client.get_object(Bucket=bucket, Key=key)
        df = pd.read_parquet(io.BytesIO(s3_object['Body'].read()))
        df.columns = [col.lower().replace(' ', '_') for col in df.columns]
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return df
    except ClientError as e:
        if e.response['Error']['Code'] == 'NoSuchKey':
            logger.info(f"No historical file found at s3://{bucket}/{key}.")
            return pd.DataFrame()
        else:
            raise

def fetch_dynamodb_data(table, symbol, start_date_str):
    logger.info(f"Fetching latest daily data for '{symbol}' from DynamoDB since {start_date_str}...")
    items = []
    query_params = {'KeyConditionExpression': Key('symbol').eq(symbol) & Key('trade_date').gt(start_date_str)}
    response = table.query(**query_params)
    items.extend(response.get('Items', []))
    while 'LastEvaluatedKey' in response:
        query_params['ExclusiveStartKey'] = response['LastEvaluatedKey']
        response = table.query(**query_params)
        items.extend(response.get('Items', []))
    if not items:
        logger.info("No new daily data found in DynamoDB.")
        return pd.DataFrame()
    logger.info(f"Successfully fetched {len(items)} new records from DynamoDB.")
    df = pd.DataFrame(items)
    df['trade_date'] = pd.to_datetime(df['trade_date'], format='mixed')
    for col in df.columns:
        if col not in ['trade_date', 'symbol']:
             df[col] = pd.to_numeric(df[col], errors='coerce')
    return df
    
def lambda_handler(event, context):
    """
    Main entry point for the AWS Lambda function.
    """
    logger.info("Signal processing Lambda function started.")
    # Get config from environment variables for flexibility
    S3_BUCKET = "tradeastra-historical-data"
    S3_FOLDER ="HD_Lambda"
    STOCK_TABLE_NAME = "TradeAstra-Stock-Table"
    DAILY_DATA_TABLE_NAME = "TradeAstraDailyData"
    SIGNAL_TABLE_NAME = "TradeAstra-Daily-Signal"
    cutoff_date = datetime.now() - timedelta(days=730)
    try:
        # Ensure the output signal table exists before proceeding
        signal_table = dynamodb.Table(SIGNAL_TABLE_NAME)
        stock_table = dynamodb.Table(STOCK_TABLE_NAME)
        daily_data_table = dynamodb.Table(DAILY_DATA_TABLE_NAME)
        stock_list = fetch_stock_list(stock_table)
        if not stock_list:
            return {'statusCode': 200, 'body': json.dumps("No stocks to process.")}
    except Exception as e:
        logger.error(f"Failed during initialization or fetching stock list: {e}", exc_info=True)
        return {'statusCode': 500, 'body': json.dumps(f"Failed during initialization: {e}")}
    processed_count = 0
    for symbol in stock_list:
        try:
            logger.info(f"--- Processing symbol: {symbol} ---")
            s3_key = f"{S3_FOLDER}/{symbol}.parquet"
            s3_df = load_s3_data(S3_BUCKET, s3_key)
            last_s3_date_str = s3_df['trade_date'].max().strftime('%Y-%m-%d %H:%M:%S') if not s3_df.empty else '1970-01-01 00:00:00'
            dynamo_df = fetch_dynamodb_data(daily_data_table, symbol, last_s3_date_str)
            combined_df = pd.concat([s3_df, dynamo_df], ignore_index=True)
            combined_df.drop_duplicates(subset=['trade_date'], keep='last', inplace=True)
            combined_df.sort_values(by='trade_date', inplace=True)
            if combined_df.empty:
                logger.warning(f"No data available for {symbol}. Skipping.")
                continue
            analysis_df = combined_df[combined_df['trade_date'] >= cutoff_date].copy()
            if analysis_df.empty:
                logger.warning(f"No data for {symbol} in the last 2 years. Skipping.")
                continue
            start_date_str = analysis_df['trade_date'].min().strftime('%Y-%m-%d')
            end_date_str = analysis_df['trade_date'].max().strftime('%Y-%m-%d')
            logger.info(f"Using data for analysis from {start_date_str} to {end_date_str} ({len(analysis_df)} records).")
            # Calculate all indicators
            analysis_df['SMA_20'] = calculate_sma(analysis_df, 20)
            analysis_df['SMA_50'] = calculate_sma(analysis_df, 50)
            analysis_df['SMA_200'] = calculate_sma(analysis_df, 200)
            analysis_df['RSI_14'] = calculate_rsi(analysis_df, 14)
            analysis_df['BBM'], analysis_df['BBU'], analysis_df['BBL'] = calculate_bollinger_bands(analysis_df)
            analysis_df['OBV'] = calculate_obv(analysis_df)
            analysis_df['MACD'], analysis_df['MACD_Signal'], analysis_df['MACD_Hist'] = calculate_macd(analysis_df)
            analysis_df['Bandwidth'] = (analysis_df['BBU'] - analysis_df['BBL']) / analysis_df['BBM']
            analysis_df['prev_SMA_50'] = analysis_df['SMA_50'].shift(1)
            analysis_df['prev_SMA_200'] = analysis_df['SMA_200'].shift(1)
            analysis_df['min_bandwidth_6m'] = analysis_df['Bandwidth'].rolling(window=126).min()
            analysis_df['OBV_SMA_20'] = analysis_df['OBV'].rolling(window=20).mean()
            latest_data = analysis_df.iloc[-1]
            if pd.isna(latest_data['SMA_200']):
                 logger.warning(f"Not enough data for 200-day SMA for {symbol}. Skipping.")
                 continue
            now = datetime.now()
            trend_signals = get_trend_signal(latest_data)
            signal_record = {
                'date': now.strftime('%Y-%m-%d'), 'last_close': latest_data['close'], 'stock_symbol': symbol,
                'timestamp': now.strftime('%H:%M:%S'),
                'macd': {'macd_line': latest_data['MACD'], 'macd_signal_line': latest_data['MACD_Signal'], 'macd_histogram': latest_data['MACD_Hist'], 'signal': get_macd_signal(latest_data)},
                'rsi': {'rsi_14': latest_data['RSI_14'], 'signal': get_momentum_signal(latest_data)},
                'obv': {'obv': latest_data['OBV'], 'signal': get_volume_signal(latest_data)},
                'bb20': {'bollinger_upper': latest_data['BBU'], 'bollinger_lower': latest_data['BBL'], 'signal': get_volatility_signal(latest_data)},
                'crossover': {'sma_50': latest_data['SMA_50'], 'sma_200': latest_data['SMA_200'], 'signal': trend_signals['crossover_event']},
                'trend': {'sma_20': latest_data['SMA_20'], 'sma_50': latest_data['SMA_50'], 'signal': trend_signals['trend_status']}
            }
            # Convert floats to Decimals for DynamoDB and save
            item_to_store = json.loads(json.dumps(signal_record, default=str), parse_float=decimal.Decimal)
            signal_table.put_item(Item=item_to_store)
            logger.info(f"Successfully processed and stored signals for {symbol}.")
            processed_count += 1
        except Exception as e:
            logger.error(f"An error occurred while processing {symbol}: {e}", exc_info=True)
    summary = f"Processing complete. Successfully processed {processed_count}/{len(stock_list)} stocks."
    logger.info(summary)
    return {
        'statusCode': 200,
        'body': json.dumps(summary)
    }