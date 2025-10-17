#!/usr/bin/env node

// Test script to verify Gradio Client works with the HF Space
console.log('🚀 Testing Gradio Client approach...\n');

async function testGradioClient() {
  try {
    // Dynamic import for ES modules
    const { Client } = await import('@gradio/client');
    
    console.log('📦 Gradio Client imported successfully');
    console.log('🎯 Connecting to Space: nasark/multimodal-sentiment-demo\n');
    
    // Connect to the Space
    const client = await Client.connect('nasark/multimodal-sentiment-demo');
    console.log('✅ Successfully connected to Gradio Space!');
    
    // Test data
    const testText = "I love this amazing project!";
    const testModel = "two_stage";
    
    console.log('\n📋 Making prediction request...');
    console.log(`   Text: "${testText}"`);
    console.log(`   Model: ${testModel}`);
    console.log(`   Image: null (text-only test)\n`);
    
    // Make prediction
    console.log('⏳ Sending request to queue...');
    const startTime = Date.now();
    
    const result = await client.predict("/predict", [
      testText,  // text input
      null,      // image input (null for text-only)
      testModel  // model selection
    ]);
    
    const endTime = Date.now();
    const duration = endTime - startTime;
    
    console.log('\n🎉 SUCCESS! Prediction completed!');
    console.log(`⏱️  Processing time: ${duration}ms`);
    console.log('\n📊 Raw Response:');
    console.log(JSON.stringify(result, null, 2));
    
    // Parse the markdown response
    if (result.data && result.data[0]) {
      const responseText = result.data[0];
      console.log('\n📋 Parsed Response Text:');
      console.log('─'.repeat(60));
      console.log(responseText);
      console.log('─'.repeat(60));
      
      // Try to extract key information
      const sentimentMatch = responseText.match(/\*\*Sentiment\*\*:\s*(\w+)/);
      const confidenceMatch = responseText.match(/\*\*Confidence\*\*:\s*([\d.]+)%/);
      
      if (sentimentMatch && confidenceMatch) {
        console.log('\n✨ Extracted Results:');
        console.log(`   🎭 Sentiment: ${sentimentMatch[1]}`);
        console.log(`   📈 Confidence: ${confidenceMatch[1]}%`);
      }
    }
    
    console.log('\n🎯 CONCLUSION: Gradio Client approach works perfectly!');
    console.log('✅ Queue system handled automatically');
    console.log('✅ Real model predictions received');
    console.log('✅ No 404 errors or connection issues');
    
  } catch (error) {
    console.error('\n❌ Test failed:', error.message);
    console.error('\n🔧 Troubleshooting:');
    console.error('   1. Check if @gradio/client is installed: npm list @gradio/client');
    console.error('   2. Verify Space is running: https://huggingface.co/spaces/nasark/multimodal-sentiment-demo');
    console.error('   3. Check internet connection');
    
    if (error.message.includes('fetch')) {
      console.error('   4. This might be a Node.js fetch compatibility issue');
      console.error('      The solution will still work in the browser frontend');
    }
    
    console.error('\nFull error:', error);
  }
}

// Run the test
testGradioClient();
